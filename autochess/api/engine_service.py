"""api/engine_service.py - 无 PyQt 依赖的对局引擎托管与实时画面服务"""
from __future__ import annotations
from collections import Counter, deque
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
import gc, json, logging, threading, time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple
from api.event_bus import EventBus
from api.game_detector import GameProcessDetector
from api.schemas import ActiveBondItem, EngineStatus, LogEntry, MatchState, RosterUnit
from api.season_service import SeasonDataService
from core.settings import GLOBAL_SETTINGS
from core.settings_adapter import SettingsAdapter

logger = logging.getLogger("CurrencyWarAPI.Engine")


class GameNotRunningError(RuntimeError): """未检测到《崩坏：星穹铁道》窗口"""


class AgentTakeoverActiveError(RuntimeError): """外部 Agent 正在接管操控时拒绝启动/恢复内置自动对局"""


class EmptyLineupError(RuntimeError): """当前没有在场角色，无法生成阵容码（路由层转 HTTP 409）。"""


class LineupCodecError(RuntimeError): """阵容码编解码失败（路由层转 HTTP 400 / 422）。"""


_NUMPY_MODULE: Any = None


def _numpy_module() -> Any:
    """惰性加载 numpy（避免 API 进程启动阶段额外导入开销）；失败缓存为 False。"""
    global _NUMPY_MODULE
    if _NUMPY_MODULE is None:
        try: import numpy as _np
        except Exception: _np = None
        _NUMPY_MODULE = _np or False
    return _NUMPY_MODULE or None


def sanitize_for_json(value: Any, _depth: int = 0, _max_depth: int = 10) -> Any:
    """递归净化任意对象为 JSON 安全结构（ndarray 仅留形状摘要，NaN/Inf 转 None）。"""
    if value is None or isinstance(value, (bool, int, str)): return value
    if isinstance(value, float):
        return None if value != value or value in (float("inf"), float("-inf")) else value
    if _depth >= _max_depth: return f"<max-depth:{type(value).__name__}>"
    np_mod = _numpy_module()
    if np_mod is not None and isinstance(value, np_mod.ndarray):
        return {"__type__": "ndarray", "shape": [int(x) for x in value.shape], "dtype": str(value.dtype), "omitted": True}
    if np_mod is not None and isinstance(value, np_mod.generic):
        return sanitize_for_json(value.item(), _depth + 1, _max_depth)
    if isinstance(value, dict): return {str(k): sanitize_for_json(v, _depth + 1, _max_depth) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)): return [sanitize_for_json(v, _depth + 1, _max_depth) for v in value]
    if isinstance(value, (datetime, date)): return value.isoformat()
    if isinstance(value, Path): return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__type__": type(value).__name__, "length": len(bytes(value)), "omitted": True}
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try: return sanitize_for_json(dump(), _depth + 1, _max_depth)
        except Exception: pass
    if is_dataclass(value) and not isinstance(value, type):
        try: return sanitize_for_json(asdict(value), _depth + 1, _max_depth)
        except Exception: pass
    try:
        json.dumps(value); return value
    except Exception: pass
    try: text = repr(value)
    except Exception: text = f"<{type(value).__name__}>"
    return text[:500] + "…" if len(text) > 500 else text


def _box_x(det: Dict[str, Any]) -> float:
    try: return float((det.get("box") or [0, 0, 0, 0])[0])
    except Exception: return 0.0

class EngineService:
    """面向桌面端的纯 Python 引擎控制与状态聚合服务"""

    def __init__(self, event_bus: EventBus, game_detector: GameProcessDetector, season_service: SeasonDataService,
                 settings_adapter: Optional[SettingsAdapter] = None, project_root: Optional[Path] = None) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        self.captures_dir = self.project_root / "captures"
        self.event_bus, self.game_detector, self.season_service = event_bus, game_detector, season_service
        self.settings_adapter = settings_adapter or SettingsAdapter(GLOBAL_SETTINGS)
        self._lock, self._policy_cache_lock, self._recognizer_lock = threading.RLock(), threading.RLock(), threading.RLock()
        # 只读阵容模型引擎缓存：引擎停止时前端每 5s 轮询复用同一实例，绝不重复 new ONNX 会话
        self._runner = self._recognizer = self._readonly_policy_engine = None
        # 已 stop 但线程尚未退出的 Runner：保留引用以便重试 join，并在退出前阻断 start() 重入
        self._stopping_runner: Optional[Any] = None
        self._engine_state, self._engine_text, self._dry_run, self._target_matches = "idle", "待机", False, 0
        self._is_agent_takeover_active = self._is_agent_using_recognizer = None
        self._auto_paused_by_minimize = False
        self._match_state = MatchState()
        self._logs, self._log_seq = deque(maxlen=400), 0
        self._latest_preview_bytes, self._latest_preview_ts = None, 0.0
        self._shop_slots_cache, self._shop_highlights_cache = [], {}
        self._shop_highlight_key = ((), ())
        self._char_index, self._bond_index = {}, {}
        self._rebuild_season_index()
        self.event_bus.add_hook("game.status", self._on_game_status_event)
        self.add_log("服务已就绪，正在检测《崩坏：星穹铁道》窗口")

    def _rebuild_season_index(self) -> None:
        self._char_index = {c.name: c for c in self.season_service.load_characters()}
        self._bond_index = {b.name: b for b in self.season_service.load_bonds()}

    def _on_game_status_event(self, event: Dict[str, Any]) -> None:
        data = event.get("data") or {}
        detected, minimized = bool(data.get("detected")), bool(data.get("window_minimized"))
        if detected:
            self.add_log(str(data.get("message") or "已检测到《崩坏：星穹铁道》"), "success")
            if self._auto_paused_by_minimize and self._engine_state == "paused":
                self._auto_paused_by_minimize = False
                self.add_log("游戏窗口已恢复可见，自动继续对局循环", "success")
                try: self.resume()
                except Exception as exc: logger.warning("窗口恢复后自动继续失败: %s", exc)
        elif minimized and self._engine_state in ("running", "paused"):
            # 最小化 ≠ 进程退出：只暂停（保留 Runner、战报与阵容码上下文），绝不销毁引擎
            if self._engine_state == "running":
                self._auto_paused_by_minimize = True
                self.add_log("游戏窗口已最小化，自动暂停对局循环（窗口恢复后自动继续）", "warning")
                self.pause()
            else: self.add_log("游戏窗口仍处于最小化状态，对局循环保持暂停", "info")
        elif self._engine_state in ("running", "paused"):
            self.add_log("游戏进程已退出，自动停止对局循环并保存战报", "warning")
            with self._lock: runner = self._runner
            try:
                if runner is not None and getattr(runner, "executor", None): runner.executor.abort_all()
            except Exception: pass
            self._auto_paused_by_minimize = False
            self.stop()
            try: self.export_report("both")  # 仅进程真正退出时才自动落盘战报，方便玩家复盘
            except Exception as exc: logger.warning("游戏退出后自动保存战报失败: %s", exc)
        else: self.add_log(str(data.get("message") or "未检测到《崩坏：星穹铁道》"), "info")
        self._notify_status()

    def add_log(self, message: str, level: str = "info") -> LogEntry:
        clean_level = level if level in ("info", "success", "warning", "error") else "info"
        with self._lock:
            self._log_seq += 1
            entry = LogEntry(id=self._log_seq, timestamp=datetime.now().strftime("%H:%M:%S"),
                             level=clean_level, message=str(message))  # type: ignore[arg-type]
            self._logs.appendleft(entry)
        self.event_bus.publish("engine.log", entry.model_dump())
        return entry

    def get_logs(self, limit: int = 100) -> List[LogEntry]:
        with self._lock: return list(self._logs)[: max(1, min(400, limit))]

    def set_agent_isolation_hooks(self, *, is_takeover_active: Optional[Any] = None,
                                  is_recognizer_in_use: Optional[Any] = None) -> None:
        """注入 Agent 接管互斥门禁与共享识别器占用查询。"""
        with self._lock:
            self._is_agent_takeover_active, self._is_agent_using_recognizer = is_takeover_active, is_recognizer_in_use

    @staticmethod
    def _call_hook(fn: Any, *args: Any) -> bool:
        if not callable(fn): return False
        try: return bool(fn(*args))
        except Exception: return False

    def _agent_takeover_active(self) -> bool:
        if self._call_hook(self._is_agent_takeover_active):
            return True
        agent_svc = getattr(self, "_agent_service", None) or getattr(getattr(self, "ctx", None), "agent_service", None)
        if agent_svc is not None and callable(getattr(agent_svc, "is_takeover_active", None)):
            try: return bool(agent_svc.is_takeover_active())
            except Exception: return False
        return False

    def _agent_uses_recognizer(self, recognizer: Any) -> bool:
        hook = getattr(self, "_is_agent_using_recognizer", None)
        return False if recognizer is None else self._call_hook(hook, recognizer)

    def _require_no_agent_takeover(self) -> None:
        if self._agent_takeover_active():
            raise AgentTakeoverActiveError(
                "外部 Agent 正在接管对局，已自动隔离内置自动对局与推理模型；如需切回内置自动对局请先释放 Agent 接管")

    def _require_game_running(self) -> None:
        status = self.game_detector.detect(emit_if_changed=True)
        if not status.detected: raise GameNotRunningError(status.message or "未检测到《崩坏：星穹铁道》，请先启动游戏")

    def _notify_status(self) -> None:
        self.event_bus.publish("engine.status", self.get_engine_status().model_dump())

    def _publish_status(self, status: EngineStatus) -> EngineStatus:
        self.event_bus.publish("engine.status", status.model_dump())
        return status

    def get_engine_status(self) -> EngineStatus:
        game, agent_active = self.game_detector.latest, self._agent_takeover_active()
        with self._lock:
            if agent_active:
                can_start, block_reason = False, "Agent 正在接管操控，内置自动对局已自动隔离（释放接管后可恢复）"
            else:
                can_start = bool(game.detected)
                block_reason = None if can_start else game.message
            mq = getattr(self._runner, "match_quota", None)
            q_snap = mq.snapshot() if mq is not None else {"target_matches": self._target_matches, "matches_started": 0, "quota_reached": False}
            return EngineStatus(state=self._engine_state, text=self._engine_text, dry_run=self._dry_run,
                                can_start=can_start, block_reason=block_reason,
                                target_matches=int(q_snap.get("target_matches", self._target_matches) or 0),
                                matches_started=int(q_snap.get("matches_started", 0) or 0),
                                quota_reached=bool(q_snap.get("quota_reached", False)))  # type: ignore[arg-type]

    def get_match_state(self) -> MatchState:
        """返回对局状态快照的深拷贝（绝不泄漏内部可变引用）。"""
        with self._lock: return self._match_state.model_copy(deep=True)

    def get_preview_bytes(self) -> Tuple[Optional[bytes], float]:
        with self._lock:
            if self._latest_preview_bytes is not None:
                return self._latest_preview_bytes, self._latest_preview_ts
        live_file = self.captures_dir / "live_preview.jpg"
        if live_file.exists():
            try: return live_file.read_bytes(), live_file.stat().st_mtime
            except Exception: pass
        return None, 0.0

    def _runner_policy_engine(self) -> Any:
        with self._lock: runner = self._runner
        return getattr(runner, "policy_engine", None) if runner is not None else None

    def get_readonly_policy_engine(self) -> Any:
        """获取只读策略引擎（运行中复用 Runner 实例，空闲复用缓存单例，绝不重复实例化）。"""
        runner_engine = self._runner_policy_engine()
        if runner_engine is not None: return runner_engine
        with self._policy_cache_lock:
            if self._readonly_policy_engine is None:
                self._readonly_policy_engine = None
                logger.info("只读阵容模型引擎已创建并缓存（后续轮询复用，不再重复实例化）")
            return self._readonly_policy_engine

    def _drop_readonly_policy_engine_cache(self) -> None:
        with self._policy_cache_lock: self._readonly_policy_engine = None

    def _peek_policy_engine(self) -> Any:
        runner_engine = self._runner_policy_engine()
        if runner_engine is not None: return runner_engine
        with self._policy_cache_lock: return self._readonly_policy_engine

    @staticmethod
    def _release_recognizer(recognizer: Any) -> None:
        """安全释放视觉识别器（含 ORT 会话与 CUDA 缓存）。"""
        release = getattr(recognizer, "release", None) if recognizer is not None else None
        if callable(release):
            try: release()
            except Exception as e: logger.warning("释放视觉识别器异常: %s", e)

    def _release_if_unshared(self, recognizer: Any) -> None:
        """仅在识别器未被外部 Agent 共享占用时释放（兼容仅暴露最小接口的宿主）。"""
        hook = getattr(self, "_agent_uses_recognizer", None)
        if callable(hook) and hook(recognizer): return
        self._release_recognizer(recognizer)

    def _discard_cached_recognizer(self) -> None:
        """原子摘下缓存的识别器并在锁外释放（若正被 Agent 共享占用则仅摘链不释放）。"""
        with self._lock:
            recognizer = self._recognizer
            self._recognizer = None
        self._release_if_unshared(recognizer)


    def _on_runner_quota_paused(self, quota_snap: Dict[str, Any]) -> None:
        started = int(quota_snap.get("matches_started", 0) or 0)
        target = int(quota_snap.get("target_matches", 0) or 0)
        with self._lock:
            if self._engine_state == "running":
                self._engine_state = "paused"
                self._engine_text = f"已达目标局数 ({started}/{target})"
        self.add_log(f"已达到定量目标局数 ({started}/{target})，自动暂停运行（点击继续将开启新一轮计数）", "success")
        self._notify_status()

    def _on_runner_failsafe_paused(self, reason: str) -> None:
        with self._lock:
            if self._engine_state in ("running", "paused"):
                self._engine_state = "paused"
                self._engine_text = "急停暂停（移开鼠标点继续可无损恢复）"
        self.add_log(f"物理急停触发（{reason}），已锁存键鼠并保留全部局内记忆；移开鼠标后点击「继续」或按 F7 即可恢复。", "warning")
        self._notify_status()

    def get_saved_session(self) -> Dict[str, Any]:
        """读取最近 1 局可续打的持久化对局进度摘要。"""
        from core.state_machine._session.store import MatchSessionStore
        store = MatchSessionStore()
        try:
            return store.get_saved_session_summary()
        finally:
            store.close()

    def delete_saved_session(self) -> Dict[str, Any]:
        """手动删除本地保存的最近 1 局进度快照（引擎运行/暂停中拒绝删除）。"""
        with self._lock:
            if self._engine_state in ("running", "starting", "paused", "stopping"):
                raise RuntimeError("引擎正在运行或暂停中，请先彻底停止对局后再删除存档")
        from core.state_machine._session.store import MatchSessionStore
        store = MatchSessionStore()
        try:
            deleted = bool(store.delete_saved_session())
        finally:
            store.close()
        if deleted:
            self.add_log("已手动删除最近一局的持久化存档", "info")
        return {"ok": True, "deleted": deleted}

    def start(self, dry_run: bool = False, target_matches: int = 0, resume_session: bool = False) -> EngineStatus:
        """启动自动对局（idle -> starting -> running / error）；重活在锁外执行以免阻塞轮询。"""
        self._require_no_agent_takeover()
        self._require_game_running()
        # 启动新 Runner 前先彻底释放截图/图片测试遗留的缓存识别器，杜绝两份识别器同时驻留显存
        self._discard_cached_recognizer()
        with self._lock:
            # 锁内二次校验 Agent 接管态，彻底关闭 start() 与 claim_takeover() 的 TOCTOU 窗口
            self._require_no_agent_takeover()
            self._reap_stopping_runner_locked()
            if self._stopping_runner is not None:
                return self.get_engine_status()  # 旧线程仍存活：硬拦截重入
            if self._engine_state in ("running", "starting", "stopping"):
                return self.get_engine_status()  # 并发重复启动/停止：绝不重入
            resuming = self._engine_state == "paused" and self._runner is not None
            target_n = max(0, min(999, int(target_matches or 0)))
            if not resuming:
                self._dry_run = bool(dry_run)
                self._target_matches = target_n
                self._engine_state, self._engine_text = "starting", "正在启动…"
        if resuming: return self.resume()
        self._notify_status()
        # Runner 自带 policy_engine，只读缓存实例在此让位，避免同一进程持有两份阵容模型
        self._drop_readonly_policy_engine_cache()
        try: from core.state_machine.runner import CurrencyWarGameRunner
        except Exception as e:
            with self._lock: self._engine_state, self._engine_text = "error", "引擎加载失败"
            self.add_log(f"无法导入对局引擎: {e}", "error")
            self._publish_status(self.get_engine_status())
            raise RuntimeError(f"无法导入对局引擎: {e}") from e
        runner: Any = None
        try:
            # —— 锁外重活：构造 Runner（含 ONNX 会话加载）并启动捕获线程 ——
            runner = CurrencyWarGameRunner(
                dry_run=bool(dry_run), on_log=self._on_runner_log, on_preview=self._on_runner_preview,
                on_status_change=self._on_runner_status_change, on_state_change=self._on_runner_state_change,
                has_preview_subscribers=self.event_bus.has_subscribers,
                target_matches=self._target_matches, on_quota_paused=self._on_runner_quota_paused,
                on_failsafe_paused=self._on_runner_failsafe_paused,
                auto_restore_session=bool(resume_session))
            runner.start()
        except Exception as e:
            # 异常回滚：构造成功或半启动的 Runner 必须当场回收，绝不泄漏线程/捕获句柄
            failed_runner, runner = runner, None
            if failed_runner is not None:
                self._release_runner(failed_runner, abort_inputs=True, quiet=True)
            with self._lock:
                # 仅当仍由本次启动持有 starting 时才改写状态，避免覆盖并发 stop()/emergency_abort()
                if self._engine_state == "starting":
                    self._engine_state, self._engine_text = "error", "启动失败"
            self.add_log(f"启动对局失败: {e}", "error")
            self._publish_status(self.get_engine_status())
            raise
        with self._lock:
            # CAS 提交：启动期间可能已被 stop()/emergency_abort() 抢先改写状态
            adopt = self._engine_state == "starting"
            if adopt:
                self._runner = runner
                self._engine_state, self._engine_text = "running", "运行中"
        if not adopt:
            # CAS 失败：立即释放新建 Runner，绝不把已脱离状态机的引擎挂回服务
            self._release_runner(runner, abort_inputs=True, quiet=True)
            self.add_log("启动被并发停止/急停取消，已回收新建引擎", "warning")
            return self._publish_status(self.get_engine_status())
        self.settings_adapter.register_runner(runner)
        runner_engine = getattr(runner, "policy_engine", None)
        if runner_engine is not None: self.settings_adapter.register_policy_engine(runner_engine)
        self.add_log("已从最近存档恢复进度并继续自动对局" if resume_session else "已开始自动对局", "success")
        return self._publish_status(self.get_engine_status())
    def pause(self) -> EngineStatus:
        with self._lock:
            if self._runner is not None and hasattr(self._runner, "pause"):
                try: self._runner.pause()
                except Exception as e: logger.warning("暂停引擎异常: %s", e)
            if self._engine_state == "running":
                self._engine_state, self._engine_text = "paused", "已暂停"
                self.add_log("已暂停运行", "warning")
        return self._publish_status(self.get_engine_status())
    def resume(self) -> EngineStatus:
        self._require_no_agent_takeover()
        self._require_game_running()
        with self._lock:
            self._require_no_agent_takeover()
            if self._runner is not None and hasattr(self._runner, "resume"):
                try:
                    self._runner.resume()
                except RuntimeError as e:
                    msg = "鼠标仍在屏幕极左上角 (0, 0)，请先移开鼠标后再点击「继续」恢复运行" if "Fail-Safe corner" in str(e) else str(e)
                    self.add_log(msg, "warning")
                    raise RuntimeError(msg) from e
                except Exception as e:
                    logger.warning("恢复引擎异常: %s", e)
            if self._runner is not None:
                self._engine_state, self._engine_text = "running", "运行中"
                self.add_log("已恢复运行", "success")
        return self._publish_status(self.get_engine_status())
    def _release_runner(self, runner: Any, *, abort_inputs: bool, quiet: bool = False) -> None:
        """注销设置绑定并停止 Runner；quiet=True 用于紧急停止（异常不记日志）。"""
        try:
            self.settings_adapter.unregister_runner(runner)
            self.settings_adapter.unregister_policy_engine(getattr(runner, "policy_engine", None))
        except Exception as e:
            if not quiet: logger.warning("注销运行期设置绑定异常: %s", e)
        if abort_inputs:
            try:
                if getattr(runner, "executor", None): runner.executor.abort_all()
            except Exception: pass
        try: runner.stop()
        except Exception as e:
            if not quiet: logger.warning("停止引擎异常: %s", e)
    @staticmethod
    def _runner_thread_alive(runner: Any) -> bool:
        """Runner 调度线程是否仍存活（无线程引用时按 is_running 兜底）。"""
        if runner is None: return False
        thread = getattr(runner, "_thread", None)
        if thread is not None:
            try: return bool(thread.is_alive())
            except Exception: return False
        return bool(getattr(runner, "is_running", False))

    def _reap_stopping_runner_locked(self) -> None:
        """回收已自然退出的待停 Runner；线程仍存活时保持 stopping，阻断 start() 重入。"""
        pending = self._stopping_runner
        if pending is None: return
        if self._runner_thread_alive(pending): return
        self._stopping_runner = None
        if self._engine_state == "stopping":
            self._engine_state, self._engine_text = "idle", "待机"

    @classmethod
    def _join_runner(cls, runner: Any, timeout: float = 5.0) -> bool:
        """等待 Runner 调度线程退出并返回是否已确认退出。"""
        if runner is None: return True
        join = getattr(runner, "join", None)
        if callable(join):
            try: join(timeout=timeout)
            except TypeError:
                try: join()
                except Exception as e: logger.warning("等待引擎线程退出异常: %s", e)
            except Exception as e: logger.warning("等待引擎线程退出异常: %s", e)
        return not cls._runner_thread_alive(runner)

    def stop(self) -> EngineStatus:
        """停止自动对局（running -> stopping -> idle）；runner.stop()/join 全部在锁外执行。"""
        with self._lock:
            self._reap_stopping_runner_locked()
            early_return = (self._runner is None and self._stopping_runner is None
                            and self._engine_state in ("idle", "stopping"))
            runner = self._runner; self._runner = None
            pending = self._stopping_runner; self._stopping_runner = None
            recognizer = self._recognizer; self._recognizer = None
            if not early_return: self._engine_state, self._engine_text = "stopping", "正在停止…"
            elif self._engine_state == "stopping": self._engine_state, self._engine_text = "idle", "待机"
        if early_return:
            self._release_if_unshared(recognizer)
            return self.get_engine_status()
        self.event_bus.publish("engine.status", self.get_engine_status().model_dump())
        exited = True
        if runner is not None:
            self._release_runner(runner, abort_inputs=False)
            exited = self._join_runner(runner) and exited
        if pending is not None and pending is not runner:
            exited = self._join_runner(pending) and exited
        # 锁外释放识别器：若正被 AgentBridgeService 共享占用，保留给 Agent 继续使用，绝不误释放
        self._release_if_unshared(recognizer)
        if not exited:
            # join 未确认退出：保留待停引用并维持 stopping，绝不允许 start() 重入
            with self._lock:
                self._stopping_runner = runner if self._runner_thread_alive(runner) else pending
                if self._engine_state != "aborted":
                    self._engine_state, self._engine_text = "stopping", "正在停止（等待线程退出）…"
            self.add_log("引擎线程仍未退出，将在其结束后允许重新启动", "warning")
            return self._publish_status(self.get_engine_status())
        with self._lock:
            # 仅当仍处于本次 stop 的 stopping 阶段时才回落 idle，绝不覆盖并发 emergency_abort 的 aborted
            if self._engine_state == "stopping": self._engine_state, self._engine_text = "idle", "待机"
        self.add_log("已停止运行", "info")
        return self._publish_status(self.get_engine_status())
    def emergency_abort(self) -> EngineStatus:
        # 锁内只摘引用并置状态；stop()/join 全部在锁外执行，避免持锁阻塞轮询与恢复
        with self._lock:
            runner = self._runner; self._runner = None
            pending = self._stopping_runner; self._stopping_runner = None
            recognizer = self._recognizer; self._recognizer = None
            self._engine_state, self._engine_text = "aborted", "已紧急停止"
            self.add_log("已触发紧急停止 (Shift+Esc)", "error")
        if runner is not None: self._release_runner(runner, abort_inputs=True, quiet=True)
        if pending is not None and pending is not runner: self._join_runner(pending, timeout=2.0)
        self._release_if_unshared(recognizer)
        alive_runner = (
            runner if self._runner_thread_alive(runner)
            else (pending if pending is not runner and self._runner_thread_alive(pending) else None)
        )
        if alive_runner is not None:
            with self._lock:
                if self._stopping_runner is None:
                    self._stopping_runner = alive_runner
        return self._publish_status(self.get_engine_status())
    def capture_once(self) -> Dict[str, Any]:
        """对当前游戏窗口执行一次截图与识别测试（需游戏已启动且引擎空闲无 Agent 接管）"""
        self._require_no_agent_takeover()
        with self._lock:
            # 锁内二次校验 Agent 接管态，彻底关闭 start() 与 claim_takeover() 的 TOCTOU 窗口
            self._require_no_agent_takeover()
            self._reap_stopping_runner_locked()
            if self._engine_state != "idle" or self._runner is not None or self._stopping_runner is not None:
                raise RuntimeError(f"对局引擎当前非空闲态 ({self._engine_state})，请先停止对局后再执行单步截图识别")
        self._require_game_running()
        try:
            import cv2
            from core.infra.capture import get_shared_capture
            from core.perception.recognizer import LiveGameRecognizer  # noqa: F401  (启动期即校验感知链路可用)
        except Exception as e:
            self.add_log(f"识别模块暂不可用: {e}", "error"); raise RuntimeError(f"识别模块暂不可用: {e}") from e
        cap, frame = get_shared_capture(), None
        if hasattr(cap, "capture_single_frame"): frame = cap.capture_single_frame()
        if frame is None:
            started_here = not getattr(cap, "is_running", False)
            if started_here: cap.start()
            try: frame = cap.get_latest_frame(timeout=2.0)
            finally:
                if started_here: cap.stop()
        if frame is None:
            self.add_log("未能捕获游戏画面，请确认游戏未最小化", "warning")
            raise RuntimeError("未能捕获游戏画面，请确认游戏未最小化")
        with self._recognizer_lock:
            report = self._run_recognizer(self._get_recognizer(), frame)
        self._ingest(frame, cv2, report)
        self.add_log("单步截图识别完成", "success")
        # 递归净化：report 内含 annotated_frame / raw_frame (np.ndarray)，直接返回会触发 ASGI 序列化失败
        summary = sanitize_for_json(report) if isinstance(report, dict) else {}
        return {"ok": True, "summary": summary if isinstance(summary, dict) else {}}
    def get_shared_recognizer(self) -> Any:
        """公开的共享识别器访问器（数据工作台复用同一实例，零重复 ONNX / 捕获）。"""
        return self._get_recognizer()
    def _get_recognizer(self) -> Any:
        with self._recognizer_lock:
            with self._lock:
                if self._recognizer is not None:
                    return self._recognizer
            from core.perception.recognizer import LiveGameRecognizer
            rec = LiveGameRecognizer()
            with self._lock:
                if self._recognizer is None:
                    self._recognizer = rec
                return self._recognizer
    def shutdown(self) -> None:
        """释放托管的对局引擎、只读策略引擎缓存与视觉识别器资源。"""
        if self._engine_state in ("running", "paused", "starting", "stopping") or self._runner is not None:
            self.stop()
        with self._lock:
            rec = self._recognizer
            self._recognizer = None; self._runner = None
            pending = getattr(self, "_stopping_runner", None); self._stopping_runner = None
        if pending is not None: self._join_runner(pending, timeout=2.0)
        # 统一走共享占用检查：正被 Agent 复用的识别器只摘链、不释放
        release = getattr(self, "_release_if_unshared", None)
        if callable(release): release(rec)
        else: self._release_recognizer(rec)  # 兼容仅暴露最小接口的宿主（如测试桩）
        del rec
        self._drop_readonly_policy_engine_cache()
        try: gc.collect()  # 主动回收：让 ORT InferenceSession 常驻显存随引用释放立即归还
        except Exception: pass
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
        frame = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("图片解码失败")
        with self._recognizer_lock:
            try: recognizer = self._get_recognizer()
            except Exception as e: raise RuntimeError(f"识别模块暂不可用: {e}") from e
            report = self._run_recognizer(recognizer, frame)
        self._ingest(frame, cv2, report)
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
        """导出对局战报 (html / json / both)，诚实返回写入结果。"""
        start_ts = time.time()
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        paths = {"html": self.captures_dir / "combat_report.html", "json": self.captures_dir / "combat_report.json"}
        targets = [p for k, p in paths.items() if fmt in (k, "both")]
        failure_reason = ""
        try:
            from core.telemetry.combat_analytics import CombatTelemetryCollector
            from core.telemetry.report_exporter import ReportExporter
            with self._lock: telemetry = getattr(self._runner, "telemetry", None) if self._runner is not None else None
            exporter = ReportExporter(telemetry=telemetry if telemetry is not None else CombatTelemetryCollector())
            for kind, path in paths.items():
                if fmt in (kind, "both") and hasattr(exporter, f"export_{kind}"):
                    getattr(exporter, f"export_{kind}")(path)
        except Exception as e:
            failure_reason = f"export_failed: {e}"
            logger.warning("导出战报异常: %s", e)
        written = [str(p) for p in targets if self._written_since(p, start_ts)]
        ok = bool(written)
        if not ok and not failure_reason: failure_reason = "no_file_written"
        self.add_log(f"战报导出完成 ({fmt.upper()})" if ok else f"战报导出失败 ({fmt.upper()}): {failure_reason}",
                     "success" if ok else "error")
        return {"ok": ok, "exists": ok, "files": written, "reason": "" if ok else failure_reason, "format": fmt,
                "html_path": str(paths["html"]), "json_path": str(paths["json"])}

    @staticmethod
    def _written_since(path: Path, start_ts: float) -> bool:
        try: stat = path.stat()
        except Exception: return False
        return stat.st_size > 0 and stat.st_mtime >= start_ts
    def encode_lineup(self, heroes: Optional[List[str]] = None) -> Dict[str, Any]:
        """编码阵容码；无任何在场角色时诚实失败（由路由层转 HTTP 409）。"""
        snapshot = self.get_match_state()
        target_heroes = ([str(h).strip() for h in heroes if str(h).strip()] if heroes is not None
                         else [u.name for u in snapshot.field_units if str(u.name or "").strip()])
        if not target_heroes:
            raise EmptyLineupError("当前没有在场角色，无法生成阵容码")
        try:
            from core.season.lineup_codec import FormationLayout, LineupCodec, LineupScheme
            code = LineupCodec.encode(LineupScheme(
                name="当前阵容", carry=target_heroes[0], core_bonds=[b.name for b in snapshot.active_bonds],
                formation=FormationLayout(front=list(target_heroes))))
            return {"ok": True, "code": code, "heroes": target_heroes}
        except EmptyLineupError:
            raise
        except Exception as e:  # 诚实失败：绝不返回伪造/空的阵容码假成功
            raise LineupCodecError(f"阵容码编码失败: {e}") from e
    def decode_lineup(self, code: str) -> Dict[str, Any]:
        """解码阵容码；非法码诚实抛出异常（由路由层转 HTTP 400）。"""
        clean = str(code or "").strip()
        if not clean:
            raise LineupCodecError("阵容码不能为空")
        try:
            from core.season.lineup_codec import LineupCodec
            decoded = LineupCodec.decode(clean)
            return {"ok": True, "valid": True, "data": decoded.model_dump() if hasattr(decoded, "model_dump") else decoded}
        except Exception as e:
            raise LineupCodecError(f"阵容码无法解析: {e}") from e
    def _on_runner_log(self, msg: str) -> None:
        text = str(msg)
        if any(k in text for k in ("错误", "失败", "异常")): level = "error"
        elif "警告" in text: level = "warning"
        elif any(k in text for k in ("成功", "完成")): level = "success"
        else: level = "info"
        self.add_log(text, level)
    def _on_runner_preview(self, path: str, _report: Dict[str, Any]) -> None:
        # D4：对局帧同步时始终刷新商店槽位与高亮缓存，与预览编码解耦
        self._update_shop_cache(_report)
        data: Optional[bytes] = None
        ann_frame = _report.get("annotated_frame") if isinstance(_report, dict) else None
        if ann_frame is not None and getattr(ann_frame, "size", 0) > 0:
            try:
                import cv2
                ok, buf = cv2.imencode(".jpg", ann_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok: data = bytes(buf)
            except Exception:
                data = None
        if data is None and path:
            p = Path(path)
            if p.is_file():
                try: data = p.read_bytes()
                except Exception: data = None
        if not data: return
        now = time.time()
        with self._lock: self._latest_preview_bytes, self._latest_preview_ts = data, now
        self.event_bus.publish("engine.frame", {"ts": now})
    def _publish_state(self, payload: Dict[str, Any]) -> None:
        sig = (
            payload.get("stage"), payload.get("phase"), payload.get("round"),
            payload.get("gold"), payload.get("hp"), payload.get("board_count"),
            payload.get("bench_count"), payload.get("action_hint"),
            tuple(payload.get("shop_slots") or ()),
            len(payload.get("active_bonds") or ()),
        )
        if sig == getattr(self, "_last_published_state_sig", None):
            return
        self._last_published_state_sig = sig
        self.event_bus.publish("engine.state", payload)
        self.event_bus.publish("hud.sync", payload)
    @staticmethod
    def _format_live_action_hint(raw: str) -> str:
        """将统一策略 v3 与状态机英文描述转为简洁中文，避免前端提示栏出现英文日志。"""
        text = str(raw or "").strip()
        if not text:
            return ""
        if text == "UnifiedPolicyV3 detected btn_battle in action; waiting":
            return "策略 v3.2：检测到战斗进行中，等待结算"
        if text == "UnifiedPolicyV3 clicked protagonist select entry; keeping round unchanged":
            return "策略 v3.2：已点击主角选择入口，等待选择界面"
        state_map = {
            "combat": "备战 / 战斗阶段识别中",
            "shop": "商店界面决策中",
            "lobby": "大厅界面待机中",
            "unknown": "观察当前画面中",
            "waiting_foreground": "游戏窗口未置顶，暂停等待切回",
            "protagonist": "主角选择界面决策中",
        }
        if text.lower() in state_map:
            return state_map[text.lower()]
        import re
        m = re.match(r"^UnifiedPolicyV3\s+executed\s+(\S+)(?:\s*\(conf=([0-9.]+).*?\))?", text)
        if not m:
            return text
        code = m.group(1)
        conf_str = f"（置信度 {float(m.group(2)) * 100:.0f}%）" if m.group(2) else ""
        if code.startswith("v3_buy_slot:") or code.startswith("v3_buy:"):
            raw_idx = code.split(":", 1)[1]
            idx = int(raw_idx) + 1 if raw_idx.isdigit() else 1
            return f"策略 v3.2：购买商店第 {idx} 槽{conf_str}"
        if code.startswith("v3_deploy:"):
            raw_idx = code.split(":", 1)[1]
            idx = int(raw_idx) + 1 if raw_idx.isdigit() else 1
            return f"策略 v3.2：从备战席第 {idx} 格上场{conf_str}"
        if code.startswith("v3_retract:"):
            raw_idx = code.split(":", 1)[1]
            idx = int(raw_idx) + 1 if raw_idx.isdigit() else 1
            return f"策略 v3.2：将场上第 {idx} 位撤回备战席{conf_str}"
        if code.startswith("v3_swap_zone:"):
            raw_idx = code.split(":", 1)[1]
            idx = int(raw_idx) + 1 if raw_idx.isdigit() else 1
            return f"策略 v3.2：切换场上第 {idx} 位前/后排站位{conf_str}"
        if code.startswith("v3_sell_field:"):
            raw_idx = code.split(":", 1)[1]
            idx = int(raw_idx) + 1 if raw_idx.isdigit() else 1
            return f"策略 v3.2：出售场上第 {idx} 位角色{conf_str}"
        if code.startswith("v3_sell_bench:"):
            raw_idx = code.split(":", 1)[1]
            idx = int(raw_idx) + 1 if raw_idx.isdigit() else 1
            return f"策略 v3.2：出售备战席第 {idx} 格角色{conf_str}"
        if code.startswith("v3_equip:"):
            parts = code.split(":", 1)[1].split("->")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                return f"策略 v3.2：为场上第 {int(parts[1]) + 1} 位穿戴背包第 {int(parts[0]) + 1} 件装备{conf_str}"
            return f"策略 v3.2：穿戴背包装备{conf_str}"
        if code.startswith("v3_wrench_detach:"):
            raw_idx = code.split(":", 1)[1]
            idx = int(raw_idx) + 1 if raw_idx.isdigit() else 1
            return f"策略 v3.2：使用拆装扳手卸下场上第 {idx} 位装备{conf_str}"
        if code.startswith("v3_modal_pick:"):
            raw_idx = code.split(":", 1)[1]
            idx = int(raw_idx) + 1 if raw_idx.isdigit() else 1
            return f"策略 v3.2：选择弹窗第 {idx} 张卡片{conf_str}"
        simple_map = {
            "v3_modal_refresh": "策略 v3.2：刷新弹窗选项",
            "v3_confirm_advance": "策略 v3.2：确认并进入下一阶段",
            "v3_buy_exp": "策略 v3.2：购买经验升级",
            "v3_refresh_shop": "策略 v3.2：刷新商店",
            "v3_toggle_shop_lock": "策略 v3.2：切换商店锁定状态",
            "v3_shop_open": "策略 v3.2：点击金币展开商店",
            "v3_shop_close": "策略 v3.2：收起商店返回备战",
            "v3_end_prep": "策略 v3.2：准备完毕，点击出战",
            "v3_battle": "策略 v3.2：准备完毕，点击出战",
            "v3_pass": "策略 v3.2：本步待机观察",
        }
        if code in simple_map:
            return f"{simple_map[code]}{conf_str}"
        return f"策略 v3.2：执行对局操作{conf_str}"

    def _on_runner_status_change(self, status_dict: Dict[str, Any]) -> None:
        if not isinstance(status_dict, dict): return
        first = next((str(status_dict[k]).strip() for k in ("last_action_desc", "text", "current_state")
                      if status_dict.get(k)), "")
        hint = self._format_live_action_hint(first)
        with self._lock:
            payload = self._sync_match_state_locked(
                phase=str(status_dict.get("current_state") or "").strip() or None,
                action_hint=hint or None,
                gold_override=int(status_dict["gold"]) if status_dict.get("gold") is not None else None)
        self._publish_state(payload)
    def _on_runner_state_change(self, state_str: str) -> None:
        with self._lock: payload = self._sync_match_state_locked(phase=str(state_str or ""))
        self._publish_state(payload)
    def _sync_match_state_locked(self, phase: Optional[str] = None, action_hint: Optional[str] = None,
                                 gold_override: Optional[int] = None) -> Dict[str, Any]:
        """把 GLOBAL_MATCH_STATE / Runner 账本的最新事实合并进 MatchState 并返回其 JSON 快照。"""
        f = {k: getattr(self._match_state, k) for k in MatchState.model_fields}
        f["match_bosses"] = list(f["match_bosses"] or [None, None, None])[:3]
        f["match_bosses"] += [None] * (3 - len(f["match_bosses"]))
        f["enemy_affixes"] = list(f["enemy_affixes"])
        f["field_units"], f["bench_units"] = list(f["field_units"]), list(f["bench_units"])
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE as gms
            if getattr(gms, "stage", None): f["stage"] = str(gms.stage)
            if getattr(gms, "hp", None) is not None: f["hp"] = int(gms.hp)
            if getattr(gms, "round_num", None) is not None: f["round"] = int(gms.round_num)
            if getattr(gms, "max_pop", None) is not None and int(gms.max_pop) > 0:
                f["board_cap"] = f["level"] = int(gms.max_pop)
            partner = getattr(gms, "partner", None)
            if partner is not None:
                f["partner"] = str(getattr(partner, "display_label", "") or getattr(partner, "name", "") or "").strip()
                f["partner_name"] = str(getattr(partner, "name", "") or f["partner"]).strip()
            else: f["partner"] = f["partner_name"] = ""
            bosses = getattr(gms, "match_bosses", None)
            if bosses is not None:
                f["match_bosses"] = [str(b).strip() if b else None for b in list(bosses)[:3]]
                f["match_bosses"] += [None] * (3 - len(f["match_bosses"]))
            boss = getattr(gms, "current_boss", None)
            f["current_boss"] = str(boss).strip() if boss else ""
            affixes = getattr(gms, "enemy_affixes", None)
            if affixes is not None: f["enemy_affixes"] = [str(a).strip() for a in affixes if str(a or "").strip()]
        except Exception: pass
        ledger = getattr(self._runner, "board_ledger", None) if self._runner is not None else None
        if ledger is not None:
            raw = getattr(ledger, "current_gold", getattr(ledger, "gold", f["gold"]))
            f["gold"] = int(raw if raw is not None else f["gold"])
            raw = getattr(ledger, "round_num", None)
            if raw is not None: f["round"] = int(raw)
            raw = getattr(ledger, "max_capacity", getattr(ledger, "level", getattr(ledger, "current_pop", None)))
            if raw is not None and int(raw) > 0: f["board_cap"] = f["level"] = int(raw)
            raw = getattr(ledger, "streak", getattr(ledger, "win_streak", f["streak"]))
            f["streak"] = int(raw if raw is not None else 0)
            if not f["stage"]: f["stage"] = str(getattr(ledger, "current_stage", "") or "")
            field, bench = getattr(ledger, "field_slots", None), getattr(ledger, "bench_slots", None)
            f["field_units"] = self._extract_units(field if field is not None else getattr(ledger, "field_units", []), "board")
            f["bench_units"] = self._extract_units(bench if bench is not None else getattr(ledger, "bench_units", []), "bench")
        if gold_override is not None: f["gold"] = gold_override
        f["interest"] = min(5, max(0, f["gold"] // 10))
        if phase is not None: f["phase"] = phase
        if action_hint is not None: f["action_hint"] = action_hint
        f["active_bonds"] = bonds = self._compute_active_bonds(f["field_units"])
        f["shop_slots"] = list(self._shop_slots_cache)  # D4：帧同步时真正填充商店槽位与高亮评分
        f["shop_highlights"] = self._compute_shop_highlights(f["shop_slots"], bonds)
        f["board_count"], f["bench_count"] = len(f["field_units"]), len(f["bench_units"])
        f["board_cap"] = max(f["board_cap"], f["level"], len(f["field_units"]))
        history = list(f["gold_history"])
        if f["stage"] and (not history or history[-1].get("stage") != f["stage"] or history[-1].get("gold") != f["gold"]):
            history = (history + [{"stage": f["stage"], "gold": f["gold"]}])[-20:]
        f["gold_history"], f["updated_at"] = history, time.time()
        self._match_state = MatchState(**f)
        return self._match_state.model_dump()
    @staticmethod
    def _pick(obj: Any, names: Tuple[str, ...], default: Any = None) -> Any:
        """按优先级从 dict 或对象上取第一个真值属性。"""
        for name in names:
            value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
            if value: return value
        return default

    def _extract_units(self, raw_units: Any, zone: str) -> List[RosterUnit]:
        out: List[RosterUnit] = []
        for idx, u in enumerate(raw_units.values() if isinstance(raw_units, dict) else (raw_units or [])):
            if hasattr(u, "is_occupied") and not getattr(u, "is_occupied", True): continue
            name = str(self._pick(u, ("name", "role_name"), "") or "").strip()
            if not name or name == "empty": continue
            meta = self._char_index.get(name)
            cost = meta.cost if meta else 1
            star = int(self._pick(u, ("star",), 1) or 1)
            star_label = f"位阶 {cost}" if "阿哈" in name else "★" * max(1, min(4, star))
            items = [str(i) for i in (self._pick(u, ("equipped_items", "items", "equipment")) or []) if i]
            out.append(RosterUnit(id=f"{zone}-{idx}-{name}", name=name, cost=cost,
                                  costs=list(meta.costs) if meta else [cost], star=star, star_label=star_label,
                                  zone=zone, position=meta.position if meta else "", items=items))  # type: ignore[arg-type]
        return out
    def _compute_active_bonds(self, field_units: List[RosterUnit]) -> List[ActiveBondItem]:
        counts: Counter = Counter()
        for name in dict.fromkeys(u.name for u in field_units):
            meta = self._char_index.get(name)
            if meta: counts.update(list(meta.multi_bonds) + ([meta.single_bond] if meta.single_bond else []))
        active: List[ActiveBondItem] = []
        for bname, cnt in counts.items():
            bmeta = self._bond_index.get(bname)
            thresholds = list(bmeta.thresholds) if bmeta else []
            active_tier = max((t for t in thresholds if cnt >= t), default=0)
            if active_tier <= 0: continue
            active.append(ActiveBondItem(
                id=bmeta.id if bmeta else bname, name=bname, count=cnt, active_tier=active_tier,
                next_tier=next((t for t in thresholds if t > cnt), thresholds[-1] if thresholds else cnt),
                thresholds=thresholds, is_single=bool(bmeta.is_single) if bmeta else False))
        active.sort(key=lambda x: (x.is_single, -x.count, x.name))
        return active
    @staticmethod
    def _extract_shop_slots(report: Any) -> List[str]:
        """从识别报告中提取商店 5 槽位角色名（按 X 坐标排序）。"""
        if not isinstance(report, dict): return []
        detections = report.get("detections") or []
        if not isinstance(detections, (list, tuple)): return []
        shop_dets = [d for d in detections if isinstance(d, dict) and str(d.get("class_name") or "") == "slot_shop"]
        shop_dets.sort(key=_box_x)
        return [str(det.get("ocr_text") or "").strip() for det in shop_dets[:5]]
    def _role_score(self, engine: Any, name: str) -> float:
        """策略引擎评分；无引擎时按基础费用可信分级（绝不伪造分数）。"""
        if engine is not None and hasattr(engine, "calculate_role_score"):
            try: return float(engine.calculate_role_score(name))
            except Exception: pass
        meta = self._char_index.get(name)
        return float(meta.cost) * 10.0 if meta else 0.0

    def _compute_shop_highlights(self, shop_slots: List[str], active_bonds: List[ActiveBondItem]) -> Dict[str, str]:
        """按 policy_engine 角色评分 + 生效羁绊协同给出每槽位高亮等级（结果按快照缓存）。"""
        names = [str(n).strip() for n in shop_slots if str(n or "").strip()]
        if not names: return {}
        bond_key = tuple(sorted(str(b.name) for b in active_bonds))
        key = (tuple(names), bond_key)
        with self._lock:
            if key == self._shop_highlight_key: return dict(self._shop_highlights_cache)
        engine, bond_set, highlights = self._peek_policy_engine(), set(bond_key), {}
        for name in names:
            meta = self._char_index.get(name)
            role_bonds = set(meta.multi_bonds or []) if meta is not None else set()
            if meta is not None and meta.single_bond: role_bonds.add(str(meta.single_bond))
            total = self._role_score(engine, name) + (15.0 if role_bonds & bond_set else 0.0)
            highlights[name] = "high" if total >= 75.0 else ("medium" if total >= 45.0 else "low")
        with self._lock: self._shop_highlight_key, self._shop_highlights_cache = key, dict(highlights)
        return highlights
    def _update_shop_cache(self, report: Any) -> None:
        """用最新识别结果刷新商店槽位缓存（空结果不覆盖旧值，避免闪烁清空）。"""
        slots = self._extract_shop_slots(report)
        if not slots: return
        with self._lock:
            self._shop_slots_cache = slots
            self._shop_highlight_key = ((), ())
    def _ingest(self, frame: Any, cv2_mod: Any, report: Any) -> None:
        """编码预览帧并广播，随后把识别报告应用到对局状态。"""
        ok, buf = cv2_mod.imencode(".jpg", frame, [int(cv2_mod.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            with self._lock: self._latest_preview_bytes, self._latest_preview_ts = bytes(buf), time.time()
            self.event_bus.publish("engine.frame", {"ts": self._latest_preview_ts})
        self._apply_recognition_report(report)
    def _apply_recognition_report(self, report: Any) -> None:
        if not isinstance(report, dict): return
        self._update_shop_cache(report)
        try:
            from core.state_machine.context import PerceptionContext
            from core.state_machine.match_state import GLOBAL_MATCH_STATE as gms
            if report.get("detections"):
                gms.update_from_perception(PerceptionContext.from_recognizer_report(None, report))
        except Exception:
            pass
        with self._lock:
            if report.get("gold") is not None:
                self._match_state.gold = int(report["gold"])
                self._match_state.interest = min(5, max(0, self._match_state.gold // 10))
            if report.get("hp") is not None: self._match_state.hp = int(report["hp"])
            if report.get("stage"): self._match_state.stage = str(report["stage"])
            payload = self._sync_match_state_locked()
        self._publish_state(payload)