# -*- coding: utf-8 -*-
"""
api/engine_service.py - 无 PyQt 依赖的对局引擎托管与实时画面服务

整合了原有 PyQt 控制台的全部用户功能（自动对局、暂停/继续、单步执行、单步抓拍、
本地图片测试、保存截图、战报 HTML/JSON 导出、阵容码编解码），同时严格保留前置游戏检测门禁。
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
import gc
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from api.event_bus import EventBus
from api.game_detector import GameProcessDetector
from api.schemas import (
    ActiveBondItem,
    EngineStatus,
    LogEntry,
    MatchState,
    RosterUnit,
)
from api.season_service import SeasonDataService
from core.settings import GLOBAL_SETTINGS
from core.settings_adapter import SettingsAdapter

logger = logging.getLogger("CurrencyWarAPI.Engine")


class GameNotRunningError(RuntimeError):
    """未检测到《崩坏：星穹铁道》窗口时抛出"""


_NUMPY_MODULE: Any = None
_NUMPY_PROBED: bool = False


def _numpy_module() -> Any:
    """惰性加载 numpy（避免 API 进程启动阶段额外导入开销）。"""
    global _NUMPY_MODULE, _NUMPY_PROBED
    if not _NUMPY_PROBED:
        _NUMPY_PROBED = True
        try:
            import numpy as _np

            _NUMPY_MODULE = _np
        except Exception:
            _NUMPY_MODULE = None
    return _NUMPY_MODULE


def sanitize_for_json(value: Any, _depth: int = 0, _max_depth: int = 10) -> Any:
    """递归净化任意对象为 JSON 安全结构，杜绝 ASGI 序列化 500。

    - numpy.ndarray（如 annotated_frame / raw_frame）转为形状摘要，绝不内联像素；
    - numpy 标量、datetime/date、Path、pydantic 模型与 dataclass 统一标准化；
    - NaN / Infinity 转为 None（严格 JSON 不支持）；
    - 未知对象安全降级为截断字符串，绝不抛异常。
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if _depth >= _max_depth:
        return f"<max-depth:{type(value).__name__}>"

    np_mod = _numpy_module()
    if np_mod is not None:
        if isinstance(value, np_mod.ndarray):
            return {
                "__type__": "ndarray",
                "shape": [int(x) for x in value.shape],
                "dtype": str(value.dtype),
                "omitted": True,
            }
        if isinstance(value, np_mod.generic):
            return sanitize_for_json(value.item(), _depth + 1, _max_depth)

    if isinstance(value, dict):
        return {
            str(key): sanitize_for_json(item, _depth + 1, _max_depth)
            for key, item in list(value.items())
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [sanitize_for_json(item, _depth + 1, _max_depth) for item in list(value)]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__type__": type(value).__name__, "length": len(bytes(value)), "omitted": True}
    # pydantic / dataclass 等结构化对象优先展开，保留全部业务字段
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return sanitize_for_json(dump(), _depth + 1, _max_depth)
        except Exception:
            pass
    if is_dataclass(value) and not isinstance(value, type):
        try:
            return sanitize_for_json(asdict(value), _depth + 1, _max_depth)
        except Exception:
            pass
    try:
        json.dumps(value)
        return value
    except Exception:
        pass
    try:
        text = repr(value)
    except Exception:
        text = f"<{type(value).__name__}>"
    if len(text) > 500:
        text = text[:500] + "…"
    return text


class EngineService:
    """面向桌面端的纯 Python 引擎控制与状态聚合服务"""

    def __init__(
        self,
        event_bus: EventBus,
        game_detector: GameProcessDetector,
        season_service: SeasonDataService,
        settings_adapter: Optional[SettingsAdapter] = None,
        project_root: Optional[Path] = None,
    ) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        self.captures_dir = self.project_root / "captures"
        self.event_bus = event_bus
        self.game_detector = game_detector
        self.season_service = season_service
        self.settings_adapter = settings_adapter or SettingsAdapter(GLOBAL_SETTINGS)

        self._lock = threading.RLock()
        self._runner: Optional[Any] = None
        self._recognizer: Optional[Any] = None
        # 只读阵容模型引擎缓存：引擎停止时前端每 5s 轮询 /engine/lineup-model 复用同一实例，
        # 绝不再每次请求都新建 CurrencyWarPolicyEngine() + ONNX InferenceSession（内存泄漏根因）。
        self._readonly_policy_engine: Optional[Any] = None
        self._policy_cache_lock = threading.RLock()
        self._engine_state: str = "idle"
        self._engine_text: str = "待机"
        self._dry_run: bool = False
        self._match_state = MatchState()
        self._logs: Deque[LogEntry] = deque(maxlen=400)
        self._log_seq: int = 0
        self._latest_preview_bytes: Optional[bytes] = None
        self._latest_preview_ts: float = 0.0
        self._char_index: Dict[str, Any] = {}
        self._bond_index: Dict[str, Any] = {}
        self._rebuild_season_index()

        self.event_bus.add_hook("game.status", self._on_game_status_event)
        self.add_log("服务已就绪，正在检测《崩坏：星穹铁道》窗口")

    def _rebuild_season_index(self) -> None:
        chars = self.season_service.load_characters()
        bonds = self.season_service.load_bonds()
        self._char_index = {c.name: c for c in chars}
        self._bond_index = {b.name: b for b in bonds}

    def _on_game_status_event(self, event: Dict[str, Any]) -> None:
        data = event.get("data") or {}
        detected = bool(data.get("detected"))
        if detected:
            self.add_log(str(data.get("message") or "已检测到《崩坏：星穹铁道》"), "success")
        else:
            if self._engine_state in ("running", "paused"):
                self.add_log("游戏窗口已关闭或最小化，自动停止对局循环", "warning")
                with self._lock:
                    runner = self._runner
                if runner is not None and hasattr(runner, "executor") and getattr(runner, "executor", None):
                    try:
                        runner.executor.abort_all()
                    except Exception:
                        pass
                self.stop()
            else:
                self.add_log(str(data.get("message") or "未检测到《崩坏：星穹铁道》"), "info")
        self.event_bus.publish("engine.status", self.get_engine_status().model_dump())

    def add_log(self, message: str, level: str = "info") -> LogEntry:
        clean_level = level if level in ("info", "success", "warning", "error") else "info"
        with self._lock:
            self._log_seq += 1
            entry = LogEntry(
                id=self._log_seq,
                timestamp=datetime.now().strftime("%H:%M:%S"),
                level=clean_level,  # type: ignore[arg-type]
                message=str(message),
            )
            self._logs.appendleft(entry)
        self.event_bus.publish("engine.log", entry.model_dump())
        return entry

    def get_logs(self, limit: int = 100) -> List[LogEntry]:
        with self._lock:
            return list(self._logs)[: max(1, min(400, limit))]

    def get_engine_status(self) -> EngineStatus:
        game = self.game_detector.latest
        with self._lock:
            can_start = bool(game.detected)
            block_reason = None if can_start else game.message
            return EngineStatus(
                state=self._engine_state,  # type: ignore[arg-type]
                text=self._engine_text,
                dry_run=self._dry_run,
                can_start=can_start,
                block_reason=block_reason,
            )

    def get_match_state(self) -> MatchState:
        with self._lock:
            return self._match_state

    def get_preview_bytes(self) -> Tuple[Optional[bytes], float]:
        with self._lock:
            if self._latest_preview_bytes is not None:
                return self._latest_preview_bytes, self._latest_preview_ts
        live_file = self.captures_dir / "live_preview.jpg"
        if live_file.exists():
            try:
                return live_file.read_bytes(), live_file.stat().st_mtime
            except Exception:
                pass
        return None, 0.0

    def get_readonly_policy_engine(self) -> Any:
        """获取用于只读状态查询的策略引擎（线程安全、绝不重复实例化）。

        - 引擎运行中：直接复用 CurrencyWarGameRunner 持有的 policy_engine；
        - 引擎停止时：复用本服务缓存的只读单例，杜绝桌面前端每 5 秒轮询时
          重建 CurrencyWarPolicyEngine + ONNX InferenceSession 造成的内存泄漏。
        """
        with self._lock:
            runner = self._runner
            if runner is not None:
                runner_engine = getattr(runner, "policy_engine", None)
                if runner_engine is not None:
                    return runner_engine
        with self._policy_cache_lock:
            if self._readonly_policy_engine is None:
                from core.decision.currency_war_policy import CurrencyWarPolicyEngine

                self._readonly_policy_engine = CurrencyWarPolicyEngine()
                logger.info("只读阵容模型引擎已创建并缓存（后续轮询复用，不再重复实例化）")
            return self._readonly_policy_engine

    def _drop_readonly_policy_engine_cache(self) -> None:
        """线程安全地丢弃只读策略引擎缓存（内部自带缓存锁）。"""
        with self._policy_cache_lock:
            self._readonly_policy_engine = None

    @staticmethod
    def _release_recognizer(recognizer: Any) -> None:
        """安全释放视觉识别器（释放其 YOLO / ArcFace / DeepMetric 的 ORT 会话与 CUDA 缓存）。"""
        if recognizer is None:
            return
        release = getattr(recognizer, "release", None)
        if callable(release):
            try:
                release()
            except Exception as e:
                logger.warning("释放视觉识别器异常: %s", e)

    def _discard_cached_recognizer(self) -> None:
        """原子摘下缓存的识别器并在锁外释放，避免与启动/停止流程互相阻塞。"""
        with self._lock:
            recognizer = self._recognizer
            self._recognizer = None
        self._release_recognizer(recognizer)

    def _require_game_running(self) -> None:
        status = self.game_detector.detect(emit_if_changed=True)
        if not status.detected:
            raise GameNotRunningError(status.message or "未检测到《崩坏：星穹铁道》，请先启动游戏")

    def start(self, dry_run: bool = False) -> EngineStatus:
        self._require_game_running()
        # 启动新 Runner 前先彻底释放截图/图片测试遗留的缓存识别器，
        # 杜绝两套 LiveGameRecognizer 同时驻留 CUDA 显存（显存翻倍根因）。
        self._discard_cached_recognizer()

        with self._lock:
            if self._engine_state == "running":
                return self.get_engine_status()
            if self._engine_state == "paused" and self._runner is not None:
                return self.resume()

            # Runner 自带 policy_engine，只读缓存实例在此让位，避免同一进程持有两份阵容模型
            self._drop_readonly_policy_engine_cache()

            try:
                from core.state_machine.runner import CurrencyWarGameRunner
            except Exception as e:
                self._engine_state = "error"
                self._engine_text = "引擎加载失败"
                self.add_log(f"无法导入对局引擎: {e}", "error")
                status = self.get_engine_status()
                self.event_bus.publish("engine.status", status.model_dump())
                raise RuntimeError(f"无法导入对局引擎: {e}") from e

            try:
                self._dry_run = bool(dry_run)
                self._runner = CurrencyWarGameRunner(
                    dry_run=self._dry_run,
                    on_log=self._on_runner_log,
                    on_preview=self._on_runner_preview,
                    on_status_change=self._on_runner_status_change,
                    on_state_change=self._on_runner_state_change,
                )
                self.settings_adapter.register_runner(self._runner)
                if getattr(self._runner, "policy_engine", None) is not None:
                    self.settings_adapter.register_policy_engine(self._runner.policy_engine)

                self._runner.start()
                self._engine_state = "running"
                self._engine_text = "运行中"
                self.add_log("已开始自动对局", "success")
            except Exception as e:
                self._runner = None
                self._engine_state = "error"
                self._engine_text = "启动失败"
                self.add_log(f"启动对局失败: {e}", "error")
                status = self.get_engine_status()
                self.event_bus.publish("engine.status", status.model_dump())
                raise

        status = self.get_engine_status()
        self.event_bus.publish("engine.status", status.model_dump())
        return status

    def pause(self) -> EngineStatus:
        with self._lock:
            if self._runner is not None and hasattr(self._runner, "pause"):
                try:
                    self._runner.pause()
                except Exception as e:
                    logger.warning("暂停引擎异常: %s", e)
            if self._engine_state == "running":
                self._engine_state = "paused"
                self._engine_text = "已暂停"
                self.add_log("已暂停运行", "warning")
        status = self.get_engine_status()
        self.event_bus.publish("engine.status", status.model_dump())
        return status

    def resume(self) -> EngineStatus:
        self._require_game_running()
        with self._lock:
            if self._runner is not None and hasattr(self._runner, "resume"):
                try:
                    self._runner.resume()
                except Exception as e:
                    logger.warning("恢复引擎异常: %s", e)
            if self._runner is not None:
                self._engine_state = "running"
                self._engine_text = "运行中"
                self.add_log("已恢复运行", "success")
        status = self.get_engine_status()
        self.event_bus.publish("engine.status", status.model_dump())
        return status

    def stop(self) -> EngineStatus:
        with self._lock:
            runner = self._runner
            self._runner = None
            recognizer = self._recognizer
            self._recognizer = None
            if runner is not None:
                self.settings_adapter.unregister_runner(runner)
                self.settings_adapter.unregister_policy_engine(getattr(runner, "policy_engine", None))
                try:
                    runner.stop()
                except Exception as e:
                    logger.warning("停止引擎异常: %s", e)
            self._engine_state = "idle"
            self._engine_text = "待机"
            self.add_log("已停止运行", "info")
        # 锁外释放识别器：YOLO / ArcFace / DeepMetric 的 ORT 会话与 CUDA 缓存一并归还
        self._release_recognizer(recognizer)
        status = self.get_engine_status()
        self.event_bus.publish("engine.status", status.model_dump())
        return status

    def emergency_abort(self) -> EngineStatus:
        with self._lock:
            runner = self._runner
            self._runner = None
            recognizer = self._recognizer
            self._recognizer = None
            if runner is not None:
                self.settings_adapter.unregister_runner(runner)
                self.settings_adapter.unregister_policy_engine(getattr(runner, "policy_engine", None))
                try:
                    if hasattr(runner, "executor") and runner.executor:
                        runner.executor.abort_all()
                except Exception:
                    pass
                try:
                    runner.stop()
                except Exception:
                    pass
            self._engine_state = "aborted"
            self._engine_text = "已紧急停止"
            self.add_log("已触发紧急停止 (Shift+Esc)", "error")
        self._release_recognizer(recognizer)
        status = self.get_engine_status()
        self.event_bus.publish("engine.status", status.model_dump())
        return status

    def step_once(self) -> Dict[str, Any]:
        """执行单步识别与决策（需游戏已启动）"""
        self._require_game_running()
        with self._lock:
            runner = self._runner
        if runner is not None and hasattr(runner, "step_once"):
            res = runner.step_once()
            self.add_log("已完成一次单步执行", "success")
            return {"ok": True, "result": str(res) if res is not None else "ok"}
        return self.capture_once()

    def capture_once(self) -> Dict[str, Any]:
        """对当前游戏窗口执行一次截图与识别测试（需游戏已启动）"""
        self._require_game_running()
        try:
            import cv2
            from core.infra.capture import get_shared_capture
            from core.perception.recognizer import LiveGameRecognizer
        except Exception as e:
            self.add_log(f"识别模块暂不可用: {e}", "error")
            raise RuntimeError(f"识别模块暂不可用: {e}") from e

        cap = get_shared_capture()
        frame = None
        if hasattr(cap, "capture_single_frame"):
            frame = cap.capture_single_frame()
        if frame is None:
            started_here = False
            if not getattr(cap, "is_running", False):
                cap.start()
                started_here = True
            try:
                frame = cap.get_latest_frame(timeout=2.0)
            finally:
                if started_here:
                    cap.stop()
        if frame is None:
            self.add_log("未能捕获游戏画面，请确认游戏未最小化", "warning")
            raise RuntimeError("未能捕获游戏画面，请确认游戏未最小化")

        recognizer = self._get_recognizer()
        report = self._run_recognizer(recognizer, frame)
        self._update_preview_from_frame(frame, cv2)
        self._apply_recognition_report(report)
        self.add_log("单步截图识别完成", "success")
        # 递归净化：report 内含 annotated_frame / raw_frame (np.ndarray)，
        # 直接返回会触发 ASGI 序列化 ValueError（dictionary update sequence element #0 has length 2562）。
        summary = sanitize_for_json(report) if isinstance(report, dict) else {}
        return {"ok": True, "summary": summary if isinstance(summary, dict) else {}}

    def _get_recognizer(self) -> Any:
        with self._lock:
            if self._recognizer is None:
                from core.perception.recognizer import LiveGameRecognizer

                self._recognizer = LiveGameRecognizer()
            return self._recognizer

    def shutdown(self) -> None:
        """释放托管的对局引擎、只读策略引擎缓存与视觉识别器资源（含 CUDA 回收入口）。"""
        if self._engine_state in ("running", "paused") or self._runner is not None:
            self.stop()
        with self._lock:
            rec = self._recognizer
            self._recognizer = None
            self._runner = None
        self._release_recognizer(rec)
        self._drop_readonly_policy_engine_cache()
        # 主动回收：让 ORT InferenceSession / DINOv2 常驻显存随引用释放立即归还
        try:
            gc.collect()
        except Exception:
            pass

    def save_snapshot(self) -> Dict[str, Any]:
        """将当前最新画面保存到 captures/snapshots/ 目录"""
        raw, _ts = self.get_preview_bytes()
        if not raw:
            raise RuntimeError("当前暂无可保存的画面，请先执行一次截图识别")
        snap_dir = self.captures_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        fname = f"snap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        target = snap_dir / fname
        target.write_bytes(raw)
        self.add_log(f"截图已保存: {fname}", "success")
        return {"path": str(target), "filename": fname}

    def test_local_image(self, image_path: str) -> Dict[str, Any]:
        p = Path(image_path)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"找不到图片文件: {image_path}")
        return self.test_image_bytes(p.read_bytes(), p.name)

    def test_image_bytes(self, raw_bytes: bytes, filename: str = "upload.png") -> Dict[str, Any]:
        """离线测试上传图片（无需启动游戏）"""
        if not raw_bytes:
            raise ValueError("图片内容为空")
        try:
            import cv2
            import numpy as np
        except Exception as e:
            raise RuntimeError(f"识别模块暂不可用: {e}") from e

        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("图片解码失败")
        try:
            recognizer = self._get_recognizer()
        except Exception as e:
            raise RuntimeError(f"识别模块暂不可用: {e}") from e
        report = self._run_recognizer(recognizer, frame)
        self._update_preview_from_frame(frame, cv2)
        self._apply_recognition_report(report)
        self.add_log(f"本地图片识别完成: {filename}", "success")
        return {"ok": True, "file": filename}

    @staticmethod
    def _run_recognizer(recognizer: Any, frame: Any) -> Any:
        if hasattr(recognizer, "process_and_identify"):
            return recognizer.process_and_identify(frame)
        if hasattr(recognizer, "recognize_frame"):
            return recognizer.recognize_frame(frame)
        return {}

    def export_report(self, fmt: str = "both") -> Dict[str, Any]:
        """导出对局战报 (html / json / both)"""
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        report_html = self.captures_dir / "combat_report.html"
        report_json = self.captures_dir / "combat_report.json"
        try:
            from core.telemetry.combat_analytics import CombatTelemetryCollector
            from core.telemetry.report_exporter import ReportExporter

            telemetry = None
            with self._lock:
                if self._runner is not None:
                    telemetry = getattr(self._runner, "telemetry", None)
            if telemetry is None:
                telemetry = CombatTelemetryCollector()
            exporter = ReportExporter(telemetry=telemetry)
            if fmt in ("html", "both") and hasattr(exporter, "export_html"):
                exporter.export_html(report_html)
            if fmt in ("json", "both") and hasattr(exporter, "export_json"):
                exporter.export_json(report_json)
        except Exception as e:
            logger.warning("导出战报异常: %s", e)

        self.add_log(f"战报导出完成 ({fmt.upper()})", "success")
        return {
            "html_path": str(report_html),
            "json_path": str(report_json),
            "exists": report_html.exists() or report_json.exists(),
        }

    def encode_lineup(self, heroes: Optional[List[str]] = None) -> Dict[str, Any]:
        target_heroes = (
            [str(h).strip() for h in heroes if str(h).strip()]
            if heroes is not None
            else [u.name for u in self._match_state.field_units]
        )
        try:
            from core.season.lineup_codec import FormationLayout, LineupCodec, LineupScheme

            scheme = LineupScheme(
                name="当前阵容",
                carry=target_heroes[0] if target_heroes else "未指定",
                core_bonds=[b.name for b in self._match_state.active_bonds],
                formation=FormationLayout(front=list(target_heroes)),
            )
            code = LineupCodec.encode(scheme)
            return {"code": code, "heroes": target_heroes}
        except Exception:
            import base64
            import json

            raw = json.dumps({"season": "season_2", "heroes": target_heroes}, ensure_ascii=False).encode("utf-8")
            code = "S2_" + base64.urlsafe_b64encode(raw).decode("ascii")
            return {"code": code, "heroes": target_heroes}

    def decode_lineup(self, code: str) -> Dict[str, Any]:
        clean = str(code or "").strip()
        if not clean:
            raise ValueError("阵容码不能为空")
        try:
            from core.season.lineup_codec import LineupCodec

            decoded = LineupCodec.decode(clean)
            data = decoded.model_dump() if hasattr(decoded, "model_dump") else decoded
            return {"valid": True, "data": data}
        except Exception:
            import base64
            import json

            body = clean[3:] if clean.startswith("S2_") else clean
            parsed = json.loads(base64.urlsafe_b64decode(body.encode("ascii")).decode("utf-8"))
            return {"valid": True, "data": parsed}

    # ------------------------------------------------------------------
    # 引擎回调适配（兼容 CurrencyWarGameRunner 真实字段名）
    # ------------------------------------------------------------------
    def _on_runner_log(self, msg: str) -> None:
        text = str(msg)
        level = "info"
        if any(k in text for k in ("错误", "失败", "异常")):
            level = "error"
        elif "警告" in text:
            level = "warning"
        elif any(k in text for k in ("成功", "完成")):
            level = "success"
        self.add_log(text, level)

    def _on_runner_preview(self, path: str, _report: Dict[str, Any]) -> None:
        p = Path(path)
        if p.exists():
            try:
                data = p.read_bytes()
                with self._lock:
                    self._latest_preview_bytes = data
                    self._latest_preview_ts = time.time()
                self.event_bus.publish("engine.frame", {"ts": self._latest_preview_ts})
            except Exception:
                pass

    def _on_runner_status_change(self, status_dict: Dict[str, Any]) -> None:
        if not isinstance(status_dict, dict):
            return
        parts = []
        if status_dict.get("last_action_desc"):
            parts.append(str(status_dict["last_action_desc"]).strip())
        elif status_dict.get("text"):
            parts.append(str(status_dict["text"]).strip())
        elif status_dict.get("current_state"):
            parts.append(str(status_dict["current_state"]).strip())
        if status_dict.get("main_bond"):
            parts.append(f"主羁绊：{status_dict['main_bond']}")
        action = " · ".join(p for p in parts if p)
        phase = str(status_dict.get("current_state") or "").strip() or None
        gold_override = (
            int(status_dict["gold"])
            if status_dict.get("gold") is not None
            else None
        )
        with self._lock:
            payload = self._sync_match_state_locked(
                phase=phase,
                action_hint=action or None,
                gold_override=gold_override,
            )
        self.event_bus.publish("engine.state", payload)
        self.event_bus.publish("hud.sync", payload)

    def _on_runner_state_change(self, state_str: str) -> None:
        with self._lock:
            payload = self._sync_match_state_locked(phase=str(state_str or ""))
        self.event_bus.publish("engine.state", payload)
        self.event_bus.publish("hud.sync", payload)

    def _sync_match_state_locked(
        self,
        phase: Optional[str] = None,
        action_hint: Optional[str] = None,
        gold_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        gold = self._match_state.gold
        hp = self._match_state.hp
        stage = self._match_state.stage
        level = self._match_state.level
        board_cap = self._match_state.board_cap
        round_num = self._match_state.round
        streak = self._match_state.streak
        partner_label = self._match_state.partner
        partner_name = self._match_state.partner_name
        match_bosses: List[Optional[str]] = list(self._match_state.match_bosses or [None, None, None])[:3]
        while len(match_bosses) < 3:
            match_bosses.append(None)
        current_boss = self._match_state.current_boss
        field_units: List[RosterUnit] = list(self._match_state.field_units)
        bench_units: List[RosterUnit] = list(self._match_state.bench_units)

        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE as gms

            if getattr(gms, "stage", None):
                stage = str(gms.stage)
            if getattr(gms, "hp", None) is not None:
                hp = int(gms.hp)
            if getattr(gms, "round_num", None) is not None:
                round_num = int(gms.round_num)
            if getattr(gms, "max_pop", None) is not None and int(gms.max_pop) > 0:
                board_cap = int(gms.max_pop)
                level = int(gms.max_pop)
            p_rec = getattr(gms, "partner", None)
            if p_rec is not None:
                partner_label = str(getattr(p_rec, "display_label", "") or getattr(p_rec, "name", "") or "").strip()
                partner_name = str(getattr(p_rec, "name", "") or partner_label).strip()
            else:
                partner_label = ""
                partner_name = ""
            raw_bosses = getattr(gms, "match_bosses", None)
            if raw_bosses is not None:
                match_bosses = [str(b).strip() if b else None for b in list(raw_bosses)[:3]]
                while len(match_bosses) < 3:
                    match_bosses.append(None)
            cur_b = getattr(gms, "current_boss", None)
            current_boss = str(cur_b).strip() if cur_b else ""
        except Exception:
            pass

        runner = self._runner
        ledger = getattr(runner, "board_ledger", None) if runner is not None else None
        if ledger is not None:
            raw_gold = getattr(ledger, "current_gold", getattr(ledger, "gold", gold))
            gold = int(raw_gold if raw_gold is not None else gold)
            raw_round = getattr(ledger, "round_num", None)
            if raw_round is not None:
                round_num = int(raw_round)
            raw_cap = getattr(
                ledger,
                "max_capacity",
                getattr(ledger, "level", getattr(ledger, "current_pop", None)),
            )
            if raw_cap is not None and int(raw_cap) > 0:
                board_cap = int(raw_cap)
                level = int(raw_cap)
            raw_streak = getattr(ledger, "streak", getattr(ledger, "win_streak", streak))
            streak = int(raw_streak if raw_streak is not None else 0)
            if not stage:
                stage = str(getattr(ledger, "current_stage", "") or "")
            raw_field = getattr(ledger, "field_slots", None)
            if raw_field is None:
                raw_field = getattr(ledger, "field_units", [])
            raw_bench = getattr(ledger, "bench_slots", None)
            if raw_bench is None:
                raw_bench = getattr(ledger, "bench_units", [])
            field_units = self._extract_units(raw_field, "board")
            bench_units = self._extract_units(raw_bench, "bench")

        if gold_override is not None:
            gold = gold_override

        active_bonds = self._compute_active_bonds(field_units)
        interest = min(5, max(0, gold // 10))
        history = list(self._match_state.gold_history)
        if stage and (not history or history[-1].get("stage") != stage or history[-1].get("gold") != gold):
            history.append({"stage": stage, "gold": gold})
            history = history[-20:]

        eff_board_cap = max(board_cap, level, len(field_units))
        self._match_state = MatchState(
            stage=stage,
            phase=phase if phase is not None else self._match_state.phase,
            round=round_num,
            gold=gold,
            interest=interest,
            hp=hp,
            streak=streak,
            level=level,
            board_count=len(field_units),
            board_cap=eff_board_cap,
            bench_count=len(bench_units),
            bench_cap=9,
            partner=partner_label,
            partner_name=partner_name,
            match_bosses=match_bosses,
            current_boss=current_boss,
            action_hint=action_hint if action_hint is not None else self._match_state.action_hint,
            field_units=field_units,
            bench_units=bench_units,
            active_bonds=active_bonds,
            shop_slots=self._match_state.shop_slots,
            shop_highlights=self._match_state.shop_highlights,
            gold_history=history,
            updated_at=time.time(),
        )
        return self._match_state.model_dump()

    def _extract_units(self, raw_units: Any, zone: str) -> List[RosterUnit]:
        out: List[RosterUnit] = []
        iterable = raw_units.values() if isinstance(raw_units, dict) else (raw_units or [])
        for idx, u in enumerate(iterable):
            if hasattr(u, "is_occupied") and not getattr(u, "is_occupied", True):
                continue
            name = ""
            star = 1
            items: List[str] = []
            if isinstance(u, dict):
                name = str(u.get("name") or u.get("role_name") or "").strip()
                star = int(u.get("star") or 1)
                raw_items = u.get("equipped_items") or u.get("items") or u.get("equipment") or []
                items = [str(i) for i in raw_items if i]
            else:
                name = str(getattr(u, "name", "") or getattr(u, "role_name", "")).strip()
                star = int(getattr(u, "star", 1) or 1)
                raw_items = (
                    getattr(u, "equipped_items", None)
                    or getattr(u, "items", None)
                    or getattr(u, "equipment", None)
                    or []
                )
                items = [str(i) for i in raw_items if i]
            if not name or name == "empty":
                continue
            meta = self._char_index.get(name)
            cost = meta.cost if meta else 1
            costs = list(meta.costs) if meta else [cost]
            star_label = "★" * max(1, min(4, star))
            if "阿哈" in name:
                star_label = f"位阶 {cost}"
            out.append(
                RosterUnit(
                    id=f"{zone}-{idx}-{name}",
                    name=name,
                    cost=cost,
                    costs=costs,
                    star=star,
                    star_label=star_label,
                    zone=zone,  # type: ignore[arg-type]
                    position=meta.position if meta else "",
                    items=items,
                )
            )
        return out

    def _compute_active_bonds(self, field_units: List[RosterUnit]) -> List[ActiveBondItem]:
        seen_names = set()
        counts: Dict[str, int] = {}
        for u in field_units:
            if u.name in seen_names:
                continue
            seen_names.add(u.name)
            meta = self._char_index.get(u.name)
            if not meta:
                continue
            for b in meta.multi_bonds:
                counts[b] = counts.get(b, 0) + 1
            if meta.single_bond:
                counts[meta.single_bond] = counts.get(meta.single_bond, 0) + 1

        active: List[ActiveBondItem] = []
        for bname, cnt in counts.items():
            bmeta = self._bond_index.get(bname)
            thresholds = list(bmeta.thresholds) if bmeta else []
            active_tier = 0
            next_tier = thresholds[0] if thresholds else cnt
            for t in thresholds:
                if cnt >= t:
                    active_tier = t
                elif cnt < t:
                    next_tier = t
                    break
            if active_tier > 0:
                if cnt >= (thresholds[-1] if thresholds else cnt):
                    next_tier = thresholds[-1] if thresholds else cnt
                active.append(
                    ActiveBondItem(
                        id=bmeta.id if bmeta else bname,
                        name=bname,
                        count=cnt,
                        active_tier=active_tier,
                        next_tier=next_tier,
                        thresholds=thresholds,
                        is_single=bool(bmeta.is_single) if bmeta else False,
                    )
                )
        active.sort(key=lambda x: (x.is_single, -x.count, x.name))
        return active

    def _update_preview_from_frame(self, frame: Any, cv2_mod: Any) -> None:
        ok, buf = cv2_mod.imencode(".jpg", frame, [int(cv2_mod.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            with self._lock:
                self._latest_preview_bytes = bytes(buf)
                self._latest_preview_ts = time.time()
            self.event_bus.publish("engine.frame", {"ts": self._latest_preview_ts})

    def _apply_recognition_report(self, report: Any) -> None:
        if not isinstance(report, dict):
            return
        try:
            from core.state_machine.context import PerceptionContext
            from core.state_machine.match_state import GLOBAL_MATCH_STATE as gms

            if report.get("detections"):
                ctx = PerceptionContext.from_recognizer_report(None, report)
                gms.update_from_perception(ctx)
        except Exception:
            pass
        with self._lock:
            if "gold" in report and report["gold"] is not None:
                self._match_state.gold = int(report["gold"])
                self._match_state.interest = min(5, max(0, self._match_state.gold // 10))
            if "hp" in report and report["hp"] is not None:
                self._match_state.hp = int(report["hp"])
            if "stage" in report and report["stage"]:
                self._match_state.stage = str(report["stage"])
            payload = self._sync_match_state_locked()
        self.event_bus.publish("engine.state", payload)
        self.event_bus.publish("hud.sync", payload)
