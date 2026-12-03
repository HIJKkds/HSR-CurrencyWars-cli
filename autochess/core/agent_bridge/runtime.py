# -*- coding: utf-8 -*-
"""
core/agent_bridge/runtime.py - 货币战争「视觉感知 + 拟人操控 + 赛季知识库」统一桥接运行时

本模块完全抽离了自动决策循环：
- 只提供 `observe()`（截屏/读图 -> YOLO+ArcFace+DeepMetric+OCR -> 结构化 JSON + 语义句柄表）
- 只提供 `execute()`（按语义句柄或坐标执行 Win32 拟人键鼠操作，含前台守护、Kill-Switch 熔断与台账同步）
- 只提供 `query()`（只读查询赛季角色、羁绊、装备配方、官方攻略等静态知识）
"""
from __future__ import annotations

import difflib
import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.agent_bridge.protocol import (
    ActionResponse,
    LITE_OBSERVE_FIELDS,
    ObservationSnapshot,
    normalize_box_center,
    project_snapshot_dict,
)
from core.decision.board_ledger import BoardLedger
from core.decision.mechanics.equipment_catalog import (
    EquipmentCatalog,
    get_equipment_role_constraints,
    get_item_kind,
    is_clickable_special_item,
)
from core.decision.placement_engine import PlacementManager
from core.decision.rules.shop_rules import resolve_sell_anchor
from core.infra.action import (
    ActionExecutor,
    ClickMode,
    EmergencyAbortException,
    VK_ESCAPE,
    VK_RETURN,
    VK_SPACE,
    VK_V,
)
from core.infra.capture import get_shared_capture
from core.infra.config import get_data_dir
from core.infra.elevation import is_admin
from core.infra.geometry import get_anchor_pos, normalized_box_to_pixels
from core.season.fuzzy_matcher import extract_stage_code
from core.season.manager import get_season_manager
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.modals.base import find_modal_confirm_button, resolve_card_option_text
from core.state_machine.nodes.modals.train_shop import read_trailblaze_power
from core.state_machine.scorer import MultiModalScorer
from core.state_machine.subtasks import (
    click_target,
    drag_safe,
    extract_detection_ocr_text,
    extract_slots_ocr_if_needed,
    find_confirm_button_by_ocr,
    get_ctx_resolution,
    is_btn_battle_in_action,
)
from core.state_machine.subtasks.interaction import verify_local_slot_roi_changed

logger = logging.getLogger("AgentBridge")

_KEY_VK_MAP: Dict[str, int] = {
    "v": VK_V,
    "esc": VK_ESCAPE,
    "escape": VK_ESCAPE,
    "space": VK_SPACE,
    "enter": VK_RETURN,
    "return": VK_RETURN,
    "f": 0x46,
    "d": 0x44,
    "e": 0x45,
    "q": 0x51,
    "r": 0x52,
    "w": 0x57,
    "a": 0x41,
    "s": 0x53,
    "tab": 0x09,
}

_EVAL_STATES: Tuple[StateID, ...] = (
    StateID.SETTLEMENT,
    StateID.TEA_BREAK,
    StateID.LOBBY,
    StateID.BOSS_PREVIEW,
    StateID.ENV_SELECT,
    StateID.STRATEGY_SELECT,
    StateID.SPECIAL_MULTI_SELECT,
    StateID.SHOP_DECISION,
    StateID.SUPPLY,
    StateID.ENCOUNTER,
    StateID.PROTAGONIST_SELECT,
    StateID.COMBAT,
)

_MODAL_STATE_IDS = frozenset({
    StateID.ENV_SELECT.value,
    StateID.STRATEGY_SELECT.value,
    StateID.PROTAGONIST_SELECT.value,
    StateID.SPECIAL_MULTI_SELECT.value,
    StateID.SUPPLY.value,
    StateID.ENCOUNTER.value,
    StateID.TEA_BREAK.value,
    StateID.BOSS_PREVIEW.value,
    StateID.SETTLEMENT.value,
})


_UI_INPUT_ACTIONS = frozenset({
    "buy",
    "refresh",
    "buy_exp",
    "toggle_shop",
    "battle",
    "confirm",
    "pick_card",
    "deploy",
    "swap",
    "sell",
    "equip",
    "click_item",
    "pickup_mineral",
    "open_train_shop",
    "safe_exit",
    "click",
    "drag",
    "key",
})


def _compute_frame_fingerprint(
    frame: Optional[np.ndarray],
    prev_thumb: Optional[np.ndarray],
    prev_dhash: str,
) -> Tuple[Optional[np.ndarray], str, Dict[str, Any]]:
    """计算 64x36 灰度帧特征：亮度、帧间均差与 64-bit dHash（< 1ms）。"""
    if frame is None or getattr(frame, "size", 0) == 0:
        return prev_thumb, prev_dhash, {
            "frame_changed": True,
            "diff_mean": None,
            "brightness": None,
            "dhash": "",
        }
    try:
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        thumb = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
        brightness = round(float(np.mean(thumb)), 1)

        small9 = cv2.resize(thumb, (9, 8), interpolation=cv2.INTER_AREA)
        bits = (small9[:, 1:] > small9[:, :-1]).flatten()
        val = 0
        for b in bits:
            val = (val << 1) | int(bool(b))
        dhash = f"{val:016x}"

        if prev_thumb is not None and prev_thumb.shape == thumb.shape:
            diff_mean = round(float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32)))), 2)
            frame_changed = (diff_mean >= 1.5) or (dhash != prev_dhash)
        else:
            diff_mean = None
            frame_changed = True

        return thumb, dhash, {
            "frame_changed": bool(frame_changed),
            "diff_mean": diff_mean,
            "brightness": brightness,
            "dhash": dhash,
        }
    except Exception:
        return prev_thumb, prev_dhash, {
            "frame_changed": True,
            "diff_mean": None,
            "brightness": None,
            "dhash": "",
        }


def _strip_snapshot_coords(snap: Dict[str, Any]) -> Dict[str, Any]:
    """剥离快照内所有语义槽位与按钮的冗余像素 box/center（不影响内部句柄表）。"""
    def _strip(item: Any) -> Any:
        if isinstance(item, dict):
            return {k: v for k, v in item.items() if k not in ("box", "center")}
        return item

    out = dict(snap)
    board = snap.get("board")
    if isinstance(board, dict):
        out["board"] = {
            "front": [_strip(e) for e in (board.get("front") or ())],
            "back": [_strip(e) for e in (board.get("back") or ())],
        }
    for k in ("bench", "shop", "bag", "minerals"):
        if isinstance(snap.get(k), list):
            out[k] = [_strip(e) for e in snap[k]]
    modal = snap.get("modal")
    if isinstance(modal, dict):
        out["modal"] = {
            **modal,
            "cards": [_strip(c) for c in (modal.get("cards") or ())],
        }
    buttons = snap.get("buttons")
    if isinstance(buttons, dict):
        ob: Dict[str, Any] = {}
        for bk, bv in buttons.items():
            if isinstance(bv, dict):
                ob[bk] = _strip(bv)
            elif isinstance(bv, list):
                ob[bk] = [_strip(x) for x in bv]
            else:
                ob[bk] = bv
        out["buttons"] = ob
    return out


def _apply_observe_projection(
    full_snap: Dict[str, Any],
    *,
    compact: bool = True,
    lite: bool = False,
    fields: Optional[Sequence[str]] = None,
    unchanged: bool = False,
    diagnostics_info: Optional[Dict[str, Any]] = None,
    include_diagnostics: bool = False,
) -> Dict[str, Any]:
    """统一出口格式化：处理 unchanged、diagnostics、lite 与点路径 fields 投影。"""
    base = _strip_snapshot_coords(full_snap) if compact else dict(full_snap)
    if unchanged:
        base["unchanged"] = True
    state_id = (base.get("state") or {}).get("id")
    if diagnostics_info is not None and (include_diagnostics or state_id == StateID.UNKNOWN.value):
        base["diagnostics"] = dict(diagnostics_info)

    if fields:
        return project_snapshot_dict(base, fields)
    if lite:
        projected = project_snapshot_dict(base, LITE_OBSERVE_FIELDS)
        # lite 模式额外剔除 hud 中为 None 的字段（如非弹窗时的 modal_title），稳定压至 ≤260 字符
        hud_obj = projected.get("hud")
        if isinstance(hud_obj, dict):
            projected["hud"] = {k: v for k, v in hud_obj.items() if v is not None}
        if unchanged:
            projected["unchanged"] = True
        else:
            projected.setdefault("unchanged", False)
        return projected
    return base


def _collect_ort_providers(rec: Optional[Any]) -> List[str]:
    """回读已加载 ONNX Runtime 会话真实生效的 providers（去重、按加载顺序）。

    用于 `status()` 透出「模型真实跑在哪个后端」：GPU 版 ORT 缺 CUDA DLL 时
    会静默回落 CPU，仅看 `vision_device` 会误导排障，故在此读取各会话真实 providers。
    """
    providers: List[str] = []
    seen: set = set()
    if rec is None:
        return providers

    def _add(sess: Optional[Any]) -> None:
        if sess is None:
            return
        try:
            for p in sess.get_providers():
                if p and p not in seen:
                    seen.add(p)
                    providers.append(p)
        except Exception:
            return

    # ArcFace 闭集分类器
    arc = getattr(rec, "arcface_classifier", None)
    _add(getattr(arc, "sess", None))
    # YOLO 检测器（DirectOnnxYoloRunner / ultralytics 回退）
    yolo = getattr(rec, "yolo_model", None)
    _add(getattr(yolo, "session", None) or getattr(yolo, "sess", None))
    # DeepMetric 特征检索引擎
    me = getattr(rec, "metric_engine", None)
    _add(getattr(me, "ort_session", None))
    return providers


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def get_cli_temp_captures_dir() -> Path:
    """CLI / 插件标注截图专用临时目录（位于系统 TEMP，不污染 autochess/ 仓库，关闭守护进程时自动清理）。"""
    d = Path(tempfile.gettempdir()) / "currency_wars_cli_captures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cleanup_cli_temp_captures() -> None:
    """清理 CLI / 插件临时标注截图目录。"""
    d = Path(tempfile.gettempdir()) / "currency_wars_cli_captures"
    if d.is_dir():
        shutil.rmtree(d, ignore_errors=True)


def resolve_cli_annotated_output_path(save_annotated: Any) -> Optional[Path]:
    """将 CLI / 插件的 save_annotated 参数解析为安全的临时落盘路径。

    与本体程序 `live_preview.jpg` 单文件覆盖策略保持一致：
    - 传入 True / "temp" / "auto" -> 写入 `%TEMP%/currency_wars_cli_captures/live_annotated.jpg`（覆盖写，零堆积）；
    - 若 Agent 误传 `autochess/` 仓库内路径 -> 自动重定向至 `%TEMP%/currency_wars_cli_captures/<basename>`，防止历史截图堆积；
    - 显式传入仓库外临时路径（如单元测试 tmp_path）则尊重调用方路径。
    """
    if not save_annotated:
        return None
    temp_dir = get_cli_temp_captures_dir()
    if save_annotated is True or str(save_annotated).strip().lower() in ("true", "1", "temp", "auto"):
        return temp_dir / "live_annotated.jpg"
    raw_p = Path(str(save_annotated)).expanduser().resolve()
    try:
        from core.infra.config import get_project_root

        proj_root = Path(get_project_root()).resolve()
        raw_p.relative_to(proj_root)
        # 路径落在 autochess/ 仓库内 -> 强制改写到系统 TEMP 覆盖目录，防止历史截图堆积
        return temp_dir / (raw_p.name or "live_annotated.jpg")
    except Exception:
        return raw_p


def _imwrite_unicode(path: Path, frame: np.ndarray) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower() or ".png"
        ok, buf = cv2.imencode(suffix, frame)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


class CurrencyWarsBridge:
    """面向外部决策 Agent 的视觉感知 + 拟人操控统一运行时。"""

    def __init__(
        self,
        *,
        dry_run: bool = False,
        click_mode: ClickMode = ClickMode.PHYSICAL,
        require_foreground: bool = True,
        device: Optional[str] = None,
        recognizer: Optional[Any] = None,
        executor: Optional[ActionExecutor] = None,
        capturer: Optional[Any] = None,
        lazy_vision: bool = True,
        capture_mode: str = "on_demand",
        capture_fps: float = 2.0,
        capture_min_interval_s: float = 0.35,
    ) -> None:
        self._lock = threading.RLock()
        self.dry_run = bool(dry_run)
        self.click_mode = click_mode
        self.require_foreground = bool(require_foreground)
        self.device = device
        mode_norm = str(capture_mode or "on_demand").strip().lower()
        self.capture_mode: str = "stream" if mode_norm == "stream" else "on_demand"
        self.capture_fps: float = max(0.2, min(30.0, float(capture_fps or 2.0)))
        self.capture_min_interval_s: float = max(0.0, min(5.0, float(capture_min_interval_s)))
        self._last_live_grab_mono: float = 0.0

        self._recognizer: Optional[Any] = recognizer
        self._capturer: Optional[Any] = capturer
        self._executor: ActionExecutor = executor or ActionExecutor(
            dry_run=self.dry_run,
            default_mode=self.click_mode,
            require_foreground=self.require_foreground,
        )
        self.ledger = BoardLedger()
        self._equip_catalog: Optional[EquipmentCatalog] = None
        self._equip_manager: Optional[Any] = None
        self._policy_engine_hint: Optional[Any] = None
        self._guides_cache: Optional[Tuple[str, int, List[Any]]] = None

        self._frame_seq: int = 0
        self._last_ctx: Optional[PerceptionContext] = None
        self._last_snapshot: Optional[Dict[str, Any]] = None
        self._handle_targets: Dict[str, Dict[str, Any]] = {}
        self._last_observe_ts: float = 0.0
        self._last_observe_run_ocr: bool = True
        self._last_frame_thumb: Optional[np.ndarray] = None
        self._last_frame_dhash: str = ""
        self._last_diagnostics: Optional[Dict[str, Any]] = None

        if not lazy_vision:
            self._ensure_recognizer()

    # ------------------------------------------------------------------
    # Lazy component accessors
    # ------------------------------------------------------------------
    def _ensure_recognizer(self) -> Any:
        with self._lock:
            if self._recognizer is None:
                from core.perception.recognizer import LiveGameRecognizer

                self._recognizer = LiveGameRecognizer(
                    device=self.device,
                    enable_metric=True,
                    enable_ocr=True,
                    warmup=True,
                    save_session=False,
                )
            return self._recognizer

    def _ensure_capturer(self) -> Any:
        with self._lock:
            if self._capturer is None:
                cap = get_shared_capture(max_fps_override=self.capture_fps)
                if hasattr(cap, "set_max_fps_override"):
                    cap.set_max_fps_override(self.capture_fps)
                self._capturer = cap
            return self._capturer

    def _ensure_equip_catalog(self) -> EquipmentCatalog:
        with self._lock:
            if self._equip_catalog is None:
                self._equip_catalog = EquipmentCatalog()
            return self._equip_catalog

    def _ensure_equip_manager(self) -> Any:
        """懒加载内置装备引擎，供 equip 动作复用「随便骰子零装备铁律」等同源规则守卫。"""
        with self._lock:
            if self._equip_manager is None:
                from core.decision.equipment_engine import EquipmentManager

                self._equip_manager = EquipmentManager()
            return self._equip_manager

    def _ensure_policy_hint(self) -> Any:
        with self._lock:
            if self._policy_engine_hint is None:
                from core.decision.currency_war_policy import CurrencyWarPolicyEngine

                pe = CurrencyWarPolicyEngine()
                try:
                    pe.enable_lineup_model()
                except Exception:
                    pass
                self._policy_engine_hint = pe
            return self._policy_engine_hint

    def configure(
        self,
        *,
        dry_run: Optional[bool] = None,
        require_foreground: Optional[bool] = None,
        click_mode: Optional[str] = None,
        capture_mode: Optional[str] = None,
        capture_fps: Optional[float] = None,
        capture_min_interval_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if dry_run is not None:
                self.dry_run = bool(dry_run)
                self._executor.dry_run = self.dry_run
            if require_foreground is not None:
                self.require_foreground = bool(require_foreground)
                self._executor.require_foreground = self.require_foreground
            if click_mode is not None:
                mode_norm = str(click_mode).strip().lower()
                for m in ClickMode:
                    if m.value == mode_norm:
                        self.click_mode = m
                        self._executor.default_mode = m
                        break
            if capture_mode is not None:
                cm = str(capture_mode).strip().lower()
                if cm in ("on_demand", "stream"):
                    self.capture_mode = cm
                    if cm == "on_demand" and self._capturer is not None and getattr(self._capturer, "is_running", False):
                        try:
                            self._capturer.stop()
                        except Exception:
                            pass
            if capture_fps is not None:
                self.capture_fps = max(0.2, min(30.0, float(capture_fps)))
                if self._capturer is not None and hasattr(self._capturer, "set_max_fps_override"):
                    self._capturer.set_max_fps_override(self.capture_fps)
            if capture_min_interval_s is not None:
                self.capture_min_interval_s = max(0.0, min(5.0, float(capture_min_interval_s)))
            return self.status()

    def status(self, *, lite: bool = False) -> Dict[str, Any]:
        with self._lock:
            cap = self._capturer
            hwnd = None
            win_title = ""
            capture_running = False
            if cap is not None:
                capture_running = bool(getattr(cap, "is_running", False))
                try:
                    hwnd, win_title = cap.find_game_window()
                except Exception:
                    hwnd, win_title = None, ""
            else:
                try:
                    hwnd = self._executor.get_game_hwnd()
                except Exception:
                    hwnd = None
            is_fg = False
            try:
                is_fg = bool(self._executor.is_game_foreground(hwnd=hwnd)) if hwnd else False
            except Exception:
                is_fg = False

            if lite:
                return {
                    "ok": True,
                    "admin": bool(is_admin()),
                    "dry_run": self.dry_run,
                    "window": {
                        "found": bool(hwnd),
                        "foreground": is_fg,
                    },
                }

            rec = self._recognizer
            ort_providers = _collect_ort_providers(rec)
            return {
                "ok": True,
                "admin": bool(is_admin()),
                "dry_run": self.dry_run,
                "click_mode": self.click_mode.value,
                "require_foreground": self.require_foreground,
                "window": {
                    "found": bool(hwnd),
                    "hwnd": int(hwnd) if hwnd else None,
                    "title": str(win_title or ""),
                    "foreground": is_fg,
                },
                "capture_running": capture_running,
                "capture_mode": self.capture_mode,
                "capture_fps": self.capture_fps,
                "capture_min_interval_s": self.capture_min_interval_s,
                "vision_loaded": rec is not None,
                "vision_device": str(getattr(rec, "device", "")) if rec is not None else "",
                "arcface_loaded": bool(getattr(rec, "arcface_classifier", None) is not None) if rec is not None else False,
                "ort_providers": ort_providers,
                "frame_seq": self._frame_seq,
                "last_observe_age_s": round(time.time() - self._last_observe_ts, 2) if self._last_observe_ts > 0 else None,
                "last_state": (self._last_snapshot or {}).get("state", {}).get("id") if self._last_snapshot else None,
                "ledger_round": int(getattr(self.ledger, "round_num", 1) or 1),
            }

    def close(self) -> None:
        with self._lock:
            if self._capturer is not None:
                try:
                    if getattr(self._capturer, "is_running", False) and hasattr(self._capturer, "stop"):
                        self._capturer.stop()
                except Exception:
                    pass
                self._capturer = None
            if self._recognizer is not None and hasattr(self._recognizer, "release"):
                try:
                    self._recognizer.release()
                except Exception:
                    pass
                self._recognizer = None
            cleanup_cli_temp_captures()

    # ------------------------------------------------------------------
    # Vision observation -> structured snapshot + handle map
    # ------------------------------------------------------------------
    def _grab_live_frame(self, timeout_s: float = 2.0) -> Tuple[Optional[np.ndarray], str]:
        """CLI 低频按需抓帧：默认 `on_demand` 单帧捕获（空闲 0% 截屏开销），流模式上限 2 FPS。"""
        cap = self._ensure_capturer()
        if self.capture_min_interval_s > 0.0 and self._last_live_grab_mono > 0.0:
            gap = self.capture_min_interval_s - (time.monotonic() - self._last_live_grab_mono)
            if gap > 0.0:
                time.sleep(min(gap, self.capture_min_interval_s))

        # 1. 默认 on_demand 模式：仅在 observe 时按需抓取单帧，不常驻后台 60fps WGC/BitBlt 线程
        if self.capture_mode == "on_demand":
            if hasattr(cap, "capture_single_frame"):
                try:
                    single = cap.capture_single_frame(timeout=max(0.5, float(timeout_s)))
                except TypeError:
                    single = cap.capture_single_frame()
                if single is not None and getattr(single, "size", 0) > 0:
                    self._last_live_grab_mono = time.monotonic()
                    return single, "live:on_demand"
            if getattr(cap, "is_running", False) and hasattr(cap, "get_latest_frame"):
                frame = cap.get_latest_frame(timeout=0.25)
                if frame is not None and getattr(frame, "size", 0) > 0:
                    self._last_live_grab_mono = time.monotonic()
                    return frame, "live:stream"
            return None, "live:window_not_found"

        # 2. 低频 stream 模式（由 max_fps_override 限速，默认 2 FPS）
        if hasattr(cap, "set_max_fps_override"):
            cap.set_max_fps_override(self.capture_fps)
        if not getattr(cap, "is_running", False):
            started = bool(cap.start())
            if not started:
                single = cap.capture_single_frame() if hasattr(cap, "capture_single_frame") else None
                if single is not None and getattr(single, "size", 0) > 0:
                    self._last_live_grab_mono = time.monotonic()
                    return single, "live:single"
                return None, "live:window_not_found"
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        frame = None
        while time.monotonic() < deadline:
            frame = cap.get_latest_frame(timeout=0.25)
            if frame is not None and getattr(frame, "size", 0) > 0:
                self._last_live_grab_mono = time.monotonic()
                return frame, "live:low_fps_stream"
            time.sleep(0.05)
        if hasattr(cap, "capture_single_frame"):
            frame = cap.capture_single_frame()
            if frame is not None and getattr(frame, "size", 0) > 0:
                self._last_live_grab_mono = time.monotonic()
                return frame, "live:single"
        return None, "live:no_frame"

    def observe(
        self,
        *,
        image_path: Optional[str] = None,
        run_ocr: bool = True,
        save_annotated: Optional[str] = None,
        with_hints: bool = False,
        compact: bool = True,
        lite: bool = False,
        fields: Optional[Sequence[str]] = None,
        diagnostics: bool = False,
        frame_override: Optional[np.ndarray] = None,
        report_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """采集当前画面（或指定离线图片），运行视觉感知管线并返回结构化观测 JSON。

        Token 优化机制：
        - 默认 `compact=True`（省略冗余像素 box/center，不影响语义句柄操控）；
        - 支持 `lite=True`（仅回 state + hud，≤ 300 字符）与 `fields=[...]` 点路径投影；
        - 实时帧未变去重：灰度下采样均差 < 1.5 且 dHash 相同则免重跑 YOLO/OCR，返回 `unchanged: True`；
        - `diagnostics=True` 或 `state.id == "unknown"` 自动附带像素亮度/帧差/dHash 诊断。
        """
        with self._lock:
            t0 = time.perf_counter()
            source = "live"
            frame: Optional[np.ndarray] = frame_override

            if frame is None and image_path:
                img_p = Path(image_path).expanduser().resolve()
                frame = _imread_unicode(img_p)
                if frame is None:
                    return {
                        "ok": False,
                        "error": f"无法读取图片文件: {img_p}",
                    }
                source = f"image:{img_p}"
            elif frame is None and report_override is None:
                frame, source = self._grab_live_frame()
                if frame is None:
                    return {
                        "ok": False,
                        "error": "未捕获到《崩坏：星穹铁道》游戏画面（请确认游戏已启动且窗口未最小化，或传入 --image 进行离线测试）",
                        "source": source,
                    }

            t_cap_ms = (time.perf_counter() - t0) * 1000.0

            # 计算轻量帧指纹（< 1ms），用于帧未变去重与 unknown 诊断
            thumb, dhash, diag_info = _compute_frame_fingerprint(
                frame,
                self._last_frame_thumb,
                self._last_frame_dhash,
            )

            # 帧未变去重：仅在真实图像（非 report_override、非 save_annotated）且同 OCR 配置、15s 内命中
            can_dedup = (
                report_override is None
                and not save_annotated
                and frame is not None
                and self._last_snapshot is not None
                and not diag_info.get("frame_changed", True)
                and bool(run_ocr) == self._last_observe_run_ocr
                and (not with_hints or "hints" in self._last_snapshot)
                and (time.time() - self._last_observe_ts) <= 15.0
            )
            if can_dedup:
                self._last_diagnostics = diag_info
                return _apply_observe_projection(
                    self._last_snapshot,
                    compact=bool(compact),
                    lite=bool(lite),
                    fields=fields,
                    unchanged=True,
                    diagnostics_info=diag_info,
                    include_diagnostics=bool(diagnostics),
                )

            t1 = time.perf_counter()

            if report_override is not None:
                report = dict(report_override)
            else:
                rec = self._ensure_recognizer()
                if save_annotated:
                    report = rec.process_and_identify(
                        frame,
                        save_session=False,
                        write_preview_file=False,
                        render_annotations=True,
                    )
                else:
                    report = rec.recognize(
                        frame,
                        run_ocr=bool(run_ocr),
                        run_metric=True,
                    )

            t_vis_ms = (time.perf_counter() - t1) * 1000.0

            ctx = PerceptionContext.from_recognizer_report(frame, report)
            self.ledger.sync_from_perception(ctx)

            annotated_saved: Optional[str] = None
            if save_annotated:
                ann_frame = report.get("annotated_frame")
                if ann_frame is None and frame is not None:
                    ann_frame = frame
                if ann_frame is not None:
                    out_p = resolve_cli_annotated_output_path(save_annotated)
                    if out_p is not None and _imwrite_unicode(out_p, ann_frame):
                        annotated_saved = str(out_p)

            snapshot = self._build_snapshot(
                ctx=ctx,
                report=report,
                source=source,
                latency_ms={
                    "capture": round(t_cap_ms, 1),
                    "vision": round(t_vis_ms, 1),
                    "total": round((time.perf_counter() - t0) * 1000.0, 1),
                },
                annotated_image=annotated_saved,
                with_hints=with_hints,
                run_ocr=bool(run_ocr),
            )
            self._frame_seq += 1
            snapshot.frame_id = self._frame_seq
            self._last_ctx = ctx
            self._last_observe_ts = time.time()
            self._last_observe_run_ocr = bool(run_ocr)
            if frame is not None and report_override is None:
                self._last_frame_thumb = thumb
                self._last_frame_dhash = dhash
            self._last_diagnostics = diag_info

            full_snap = snapshot.to_dict()
            full_snap["ok"] = True
            self._last_snapshot = full_snap
            return _apply_observe_projection(
                full_snap,
                compact=bool(compact),
                lite=bool(lite),
                fields=fields,
                unchanged=False,
                diagnostics_info=diag_info,
                include_diagnostics=bool(diagnostics),
            )

    def _build_snapshot(
        self,
        *,
        ctx: PerceptionContext,
        report: Dict[str, Any],
        source: str,
        latency_ms: Dict[str, float],
        annotated_image: Optional[str],
        with_hints: bool,
        run_ocr: bool = True,
    ) -> ObservationSnapshot:
        sw, sh = get_ctx_resolution(ctx)
        dets = list(getattr(ctx, "detections", ()) or ())
        extra = dict(getattr(ctx, "extra_info", None) or {})
        season_mgr = get_season_manager()

        # 1. 多模态状态打分（纯感知分类，不触发任何自动动作；ScorerResult 继承自 float）
        state_scores: List[Tuple[StateID, float]] = []
        for sid in _EVAL_STATES:
            try:
                res = MultiModalScorer.evaluate_state(sid, ctx)
                sc = float(res) if res is not None else 0.0
            except Exception:
                sc = 0.0
            if sc > 0.0:
                state_scores.append((sid, round(sc, 4)))
        state_scores.sort(key=lambda pair: pair[1], reverse=True)
        top_state_id = state_scores[0][0].value if state_scores else StateID.UNKNOWN.value
        top_state_score = state_scores[0][1] if state_scores else 0.0

        alias_map = get_data_repository().get_json("character_alias.json", default={}) or {}

        def _pretty_role_name(raw_n: str) -> str:
            s = str(raw_n or "").strip()
            if not s or s.lower() == "empty":
                return ""
            mapped = alias_map.get(s) or alias_map.get(s.lower())
            if mapped:
                return str(mapped).strip()
            if season_mgr:
                res_n = season_mgr.resolve_character_name(s)
                if res_n:
                    return str(res_n).strip()
            return s

        # 2. HUD 字段汇总（run_ocr=False 时禁止回落未初始化台账默认值 0，避免静默误报 gold=0）
        if run_ocr:
            stage_code = str(extra.get("stage_code") or extra.get("stage") or extra.get("_cached_stage_code") or "").strip()
            if not stage_code:
                for d in dets:
                    if d.get("class_name") == "num_stage":
                        parsed = extract_stage_code(extract_detection_ocr_text(d, ctx))
                        if parsed:
                            stage_code = parsed
                            break
            hp_val = extra.get("hp")
            if hp_val is None:
                hp_val = getattr(GLOBAL_MATCH_STATE, "hp", None)
            gold_val = ctx.gold if ctx.gold is not None else getattr(self.ledger, "current_gold", None)
            cur_pop = ctx.current_pop if ctx.current_pop is not None else getattr(self.ledger, "current_pop", None)
            max_pop = ctx.max_pop if ctx.max_pop is not None else getattr(self.ledger, "max_capacity", None)
            tp_power = read_trailblaze_power(ctx, fallback_global=False)
            modal_title = str(extra.get("modal_title_text") or extra.get("_special_header_ocr") or "").strip()
        else:
            stage_code = str(extra.get("stage_code") or extra.get("stage") or "").strip()
            hp_val = extra.get("hp")
            gold_val = ctx.gold
            cur_pop = ctx.current_pop
            max_pop = ctx.max_pop
            tp_power = None
            modal_title = str(extra.get("modal_title_text") or "").strip()

        battle_dets = [d for d in dets if d.get("class_name") == "btn_battle"]
        in_action = any(is_btn_battle_in_action(b, ctx) for b in battle_dets)
        confirm_det = find_confirm_button_by_ocr(ctx) or find_modal_confirm_button(ctx)
        has_buy_exp = any(d.get("class_name") == "btn_buy_exp" for d in dets)
        has_shop_cards = any(d.get("class_name") == "slot_shop" for d in dets)
        has_live_board = bool(battle_dets) and any(d.get("class_name") == "slot_front" for d in dets)
        # 弹窗态判定：状态机命中弹窗类且存在弹窗特征（标题/确认按钮/无买经验控件的选项卡，或非备战棋盘态），
        # 避免“仅收起商店的常规备战棋盘”被误标为弹窗态。
        is_modal_state = (top_state_id in _MODAL_STATE_IDS) and (
            bool(modal_title)
            or (confirm_det is not None)
            or not has_live_board
        )
        # 弹窗态（三选一/奇美拉/补给/策略等）中 YOLO 也会把选项卡片标为 slot_shop，
        # 仅在非弹窗态（或确有商店买经验控件时）才判定 shop_open=True，避免模型把弹窗误判为商店。
        shop_open = (not is_modal_state and (has_shop_cards or has_buy_exp)) or (is_modal_state and has_buy_exp)

        hud = {
            "stage": stage_code or None,
            "gold": int(gold_val) if gold_val is not None else None,
            "hp": int(hp_val) if hp_val is not None else None,
            "current_pop": int(cur_pop) if cur_pop is not None else None,
            "max_pop": int(max_pop) if max_pop is not None else None,
            "trailblaze_power": int(tp_power) if tp_power is not None else None,
            "modal_title": modal_title or None,
            "in_action": bool(in_action),
            "shop_open": bool(shop_open),
            "is_modal": bool(is_modal_state),
            "ocr": bool(run_ocr),
        }

        # 3. 句柄表重置并填充全部可交互槽位与按钮
        handles: Dict[str, Dict[str, Any]] = {}

        # 3a. 场上前排 / 后排槽位（复用 PlacementManager 聚类切分 + BoardLedger 同步态）
        front_list: List[Dict[str, Any]] = []
        back_list: List[Dict[str, Any]] = []
        front_slots = sorted(
            [s for s in self.ledger.field_slots if getattr(s, "row", "前排") == "前排"],
            key=lambda s: (s.center[0], s.slot_id),
        )
        back_slots = sorted(
            [s for s in self.ledger.field_slots if getattr(s, "row", "") == "后排"],
            key=lambda s: (s.center[0], s.slot_id),
        )
        for idx, s in enumerate(front_slots):
            h = f"front:{idx}"
            box, center = normalize_box_center({"box": s.box, "center": s.center})
            occ = bool(s.is_occupied and s.role_name and s.role_name != "empty")
            entry = {
                "handle": h,
                "slot_id": int(s.slot_id),
                "name": _pretty_role_name(s.role_name) if occ else "",
                "star": int(s.star or 1) if occ else 0,
                "occupied": occ,
                "items": list(s.equipped_items or []),
                "box": box,
                "center": center,
            }
            front_list.append(entry)
            handles[h] = entry

        for idx, s in enumerate(back_slots):
            h = f"back:{idx}"
            box, center = normalize_box_center({"box": s.box, "center": s.center})
            occ = bool(s.is_occupied and s.role_name and s.role_name != "empty")
            entry = {
                "handle": h,
                "slot_id": int(s.slot_id),
                "name": _pretty_role_name(s.role_name) if occ else "",
                "star": int(s.star or 1) if occ else 0,
                "occupied": occ,
                "items": list(s.equipped_items or []),
                "box": box,
                "center": center,
            }
            back_list.append(entry)
            handles[h] = entry

        # 3b. 备战席槽位
        bench_list: List[Dict[str, Any]] = []
        bench_slots = sorted(list(self.ledger.bench_slots), key=lambda s: (s.center[0], s.slot_id))
        for idx, b in enumerate(bench_slots):
            h = f"bench:{idx}"
            box, center = normalize_box_center({"box": b.box, "center": b.center})
            rname = _pretty_role_name(b.role_name)
            occ = bool(b.is_occupied and rname and rname != "empty")
            entry = {
                "handle": h,
                "slot_id": int(b.slot_id),
                "name": rname if occ else "",
                "star": int(b.star or 1) if occ else 0,
                "occupied": occ,
                "clickable_box": bool(occ and is_clickable_special_item(rname)),
                "items": list(b.equipped_items or []),
                "box": box,
                "center": center,
            }
            bench_list.append(entry)
            handles[h] = entry

        # 3c. 商店卡牌 / 弹窗选项卡牌（按 X 从左到右稳定排序；缺失卡内 OCR 且存在实图时按需补齐）
        raw_shop = [d for d in dets if d.get("class_name") == "slot_shop"]
        raw_shop.sort(key=lambda d: (normalize_box_center(d)[1][0], normalize_box_center(d)[1][1]))
        if raw_shop and getattr(ctx, "frame", None) is not None:
            needs_card_ocr = any(not resolve_card_option_text(c, ctx) for c in raw_shop)
            if needs_card_ocr:
                try:
                    extract_slots_ocr_if_needed(raw_shop, ctx, force_full_det=True)
                except Exception:
                    pass
        shop_list: List[Dict[str, Any]] = []
        modal_cards: List[Dict[str, Any]] = []
        for idx, c in enumerate(raw_shop):
            box, center = normalize_box_center(c)
            name = str(c.get("name") or "")
            is_empty = bool(c.get("is_empty", False)) or name.lower() in ("", "empty")
            sim = float(c.get("similarity") or (c.get("match") or {}).get("similarity") or 0.0)
            ocr_txt = resolve_card_option_text(c, ctx)
            cost_val = c.get("cost")
            if cost_val is None and not is_empty:
                ch_cfg = season_mgr.get_character(name) if season_mgr else None
                if ch_cfg is not None:
                    cost_val = getattr(ch_cfg, "cost", None)
            if not is_modal_state or has_buy_exp:
                shop_entry = {
                    "handle": f"shop:{idx}",
                    "index": idx,
                    "name": "" if is_empty else name,
                    "cost": int(cost_val) if cost_val is not None else None,
                    "empty": is_empty,
                    "sim": round(sim, 4),
                    "ocr": ocr_txt[:120] if ocr_txt else "",
                    "box": box,
                    "center": center,
                }
                shop_list.append(shop_entry)
                handles[f"shop:{idx}"] = shop_entry

            card_entry = {
                "handle": f"card:{idx}",
                "index": idx,
                "name": "" if is_empty else name,
                "ocr": ocr_txt[:160] if ocr_txt else "",
                "sim": round(sim, 4),
                "box": box,
                "center": center,
            }
            # 正常备战商店态不再把商店 5 张卡重复塞入 modal.cards（防误判弹窗并省 Token）；
            # 但句柄表始终保留 card:i 以兼容极端未判别弹窗的 pick_card 兜底。
            if is_modal_state or not shop_open:
                modal_cards.append(card_entry)
            handles[f"card:{idx}"] = card_entry

        # 3d. 右侧背包装备/消耗品/特殊箱
        right_x = int(sw * GLOBAL_SETTINGS.equipment.right_zone_x_ratio)
        raw_bag = [
            d for d in dets
            if d.get("class_name") == "slot_item" and normalize_box_center(d)[1][0] >= right_x
        ]
        raw_bag.sort(key=lambda d: (normalize_box_center(d)[1][1], normalize_box_center(d)[1][0]))
        bag_list: List[Dict[str, Any]] = []
        for idx, it in enumerate(raw_bag):
            box, center = normalize_box_center(it)
            iname = str(it.get("name") or "")
            is_empty = bool(it.get("is_empty", False)) or iname.lower() in ("", "empty")
            if is_empty:
                continue
            h = f"bag:{len(bag_list)}"
            entry = {
                "handle": h,
                "index": len(bag_list),
                "name": iname,
                "kind": get_item_kind(iname),
                "sim": round(float(it.get("similarity") or 0.0), 4),
                "box": box,
                "center": center,
            }
            bag_list.append(entry)
            handles[h] = entry

        # 3e. 掉落晶矿
        raw_minerals = [d for d in dets if d.get("class_name") == "drop_mineral"]
        raw_minerals.sort(key=lambda d: normalize_box_center(d)[1][0])
        minerals_list: List[Dict[str, Any]] = []
        for idx, m in enumerate(raw_minerals):
            box, center = normalize_box_center(m)
            h = f"mineral:{idx}"
            entry = {"handle": h, "index": idx, "box": box, "center": center}
            minerals_list.append(entry)
            handles[h] = entry

        # 3f. 关键 UI 按钮
        def _btn_dict(det: Optional[Dict[str, Any]], handle_name: str) -> Optional[Dict[str, Any]]:
            if det is None:
                return None
            box, center = normalize_box_center(det)
            txt = str(extract_detection_ocr_text(det, ctx) or "").strip()
            obj = {"handle": handle_name, "ocr": txt, "box": box, "center": center}
            handles[handle_name] = obj
            return obj

        # confirm_det 已在 HUD 弹窗判定阶段计算，此处直接复用
        # battle_primary 严格排除确认按钮：唯一按钮是「点击空白处继续 / 确认」时，
        # 不得再把同一元素同时赋给 btn:battle 与 btn:confirm。
        battle_candidates = [
            b for b in battle_dets
            if not (confirm_det is not None and b is confirm_det)
        ]
        battle_primary = (
            max(battle_candidates, key=lambda d: normalize_box_center(d)[1][0])
            if battle_candidates
            else None
        )

        refresh_dets = sorted(
            [d for d in dets if d.get("class_name") == "btn_refresh"],
            key=lambda d: normalize_box_center(d)[1][0],
        )
        refresh_entries: List[Dict[str, Any]] = []
        for idx, rdet in enumerate(refresh_dets):
            rd = _btn_dict(rdet, f"refresh:{idx}")
            if rd is not None:
                refresh_entries.append(rd)

        buy_exp_det = next((d for d in dets if d.get("class_name") == "btn_buy_exp"), None)
        gold_det = next((d for d in dets if d.get("class_name") == "num_gold"), None)
        auto_det = next((d for d in dets if d.get("class_name") == "btn_auto_battle"), None)
        sp_shop_det = next((d for d in dets if d.get("class_name") == "slot_special_shop"), None)

        buttons = {
            "battle": _btn_dict(battle_primary, "btn:battle"),
            "confirm": _btn_dict(confirm_det, "btn:confirm"),
            "refresh": refresh_entries[0] if refresh_entries else None,
            "refresh_all": refresh_entries,
            "buy_exp": _btn_dict(buy_exp_det, "btn:buy_exp"),
            "gold": _btn_dict(gold_det, "btn:gold"),
            "auto_battle": _btn_dict(auto_det, "btn:auto_battle"),
            "special_shop": _btn_dict(sp_shop_det, "btn:special_shop"),
        }

        modal = {
            "title": modal_title or None,
            "card_count": len(modal_cards),
            "cards": modal_cards,
            "has_confirm": confirm_det is not None,
        }

        # 4. 可选只读辅助信息（绝不替 Agent 做决定，仅提供参考上下文）
        hints: Optional[Dict[str, Any]] = None
        if with_hints:
            hints = self._build_read_only_hints(
                front_list,
                back_list,
                bench_list,
                shop_list,
                hud,
                ctx=ctx,
                ledger=self.ledger,
                bag_list=bag_list,
            )

        self._handle_targets = handles
        raw_all_ocr = str(getattr(ctx, "all_ocr_text", "") or "").strip()
        return ObservationSnapshot(
            timestamp=time.time(),
            source=source,
            resolution=[int(sw), int(sh)],
            state={
                "id": top_state_id,
                "score": top_state_score,
                "candidates": [{"id": sid.value, "score": sc} for sid, sc in state_scores[:4]],
            },
            hud=hud,
            board={"front": front_list, "back": back_list},
            bench=bench_list,
            shop=shop_list,
            bag=bag_list,
            minerals=minerals_list,
            buttons=buttons,
            modal=modal,
            ocr_summary=raw_all_ocr[:600],
            latency_ms=latency_ms,
            annotated_image=annotated_image,
            hints=hints,
        )

    def _build_read_only_hints(
        self,
        front_list: List[Dict[str, Any]],
        back_list: List[Dict[str, Any]],
        bench_list: List[Dict[str, Any]],
        shop_list: List[Dict[str, Any]],
        hud: Dict[str, Any],
        *,
        ctx: Optional[PerceptionContext] = None,
        ledger: Optional[Any] = None,
        bag_list: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """纯只读参考信息：当前羁绊计数、角色定位与可选 ML 模型参考分（统一走 build_live_score_kwargs）。"""
        pe = self._ensure_policy_hint()
        board_names = [u["name"] for u in front_list + back_list if u.get("occupied") and u.get("name")]
        bench_names = [u["name"] for u in bench_list if u.get("occupied") and u.get("name")]
        bond_counts: Dict[str, int] = {}
        for nm in set(board_names):
            for b in pe.get_character_bonds(nm) or ():
                bond_counts[b] = bond_counts.get(b, 0) + 1
        missing_roles = list(pe.get_missing_lineup_role_types(board_names))
        shop_scores: Dict[str, float] = {}
        shop_names = [c["name"] for c in shop_list if not c.get("empty") and c.get("name")]
        if shop_names and getattr(pe, "lineup_model_scorer", None) and pe.lineup_model_scorer.is_available:
            try:
                from core.decision.lineup_model_scorer import build_live_score_kwargs

                bag_item_names = [b["name"] for b in (bag_list or ()) if b.get("name")] if bag_list else None
                score_kwargs = build_live_score_kwargs(
                    pe,
                    ctx=ctx,
                    ledger=ledger if ledger is not None else self.ledger,
                    hud=hud,
                    board_roles=board_names,
                    bench_roles=bench_names,
                    items=bag_item_names,
                )
                shop_scores = {
                    k: round(float(v), 2)
                    for k, v in pe.lineup_model_scorer.score_candidates(
                        board_roles=board_names,
                        bench_roles=bench_names,
                        candidate_roles=shop_names,
                        **score_kwargs,
                    ).items()
                }
            except Exception:
                shop_scores = {}
        # 纯只读事实补充：利息档位、商店卡牌羁绊/站位/已有张数（是否对子/三合一）、背包可直合配方
        interest_info: Optional[Dict[str, int]] = None
        gold_val = hud.get("gold")
        if isinstance(gold_val, int) and gold_val >= 0:
            tier = min(50, (gold_val // 10) * 10)
            interest_info = {
                "tier": tier,
                "gold_above_tier": gold_val - tier,
                "next_tier_gap": (tier + 10 - gold_val) if tier < 50 else 0,
            }

        owned_total: Dict[str, int] = {}
        owned_1star: Dict[str, int] = {}
        for slot in front_list + back_list + bench_list:
            if not slot.get("occupied"):
                continue
            nm = str(slot.get("name") or "").strip()
            if not nm:
                continue
            st = int(slot.get("star") or 1)
            owned_total[nm] = owned_total.get(nm, 0) + (1 if st <= 1 else (3 if st == 2 else 9))
            if st <= 1:
                owned_1star[nm] = owned_1star.get(nm, 0) + 1

        season_mgr = get_season_manager()
        shop_info: List[Dict[str, Any]] = []
        for c in shop_list:
            if c.get("empty") or not c.get("name"):
                continue
            nm = str(c["name"])
            ch_cfg = season_mgr.get_character(nm) if season_mgr else None
            pos_mode = getattr(ch_cfg, "position_mode", None) if ch_cfg else None
            pos_str = str(getattr(pos_mode, "value", pos_mode or "DUAL_ROLE")) if ch_cfg else ""
            bonds_list = list(pe.get_character_bonds(nm) or ())
            shop_info.append({
                "handle": c.get("handle"),
                "name": nm,
                "cost": c.get("cost"),
                "bonds": bonds_list,
                "position": pos_str,
                "owned_copies": owned_total.get(nm, 0),
                "upgrades_on_buy": owned_1star.get(nm, 0) >= 2,
            })

        craftable_recipes: List[Dict[str, Any]] = []
        if bag_list:
            cat = self._ensure_equip_catalog()
            bag_basics = [
                cat.resolve_equipment_name(str(b.get("name") or "")) or str(b.get("name") or "")
                for b in bag_list
                if b.get("name")
            ]
            bag_basics = [bn for bn in bag_basics if cat.is_basic_item(bn)]
            seen_pairs: set = set()
            for i in range(len(bag_basics)):
                for j in range(i + 1, len(bag_basics)):
                    a, b = sorted((bag_basics[i], bag_basics[j]))
                    if (a, b) in seen_pairs:
                        continue
                    prod = cat.synthesis_recipes.get((a, b)) or cat.synthesis_recipes.get((b, a))
                    if prod:
                        seen_pairs.add((a, b))
                        craftable_recipes.append({
                            "components": [a, b],
                            "product": prod,
                            "weight": round(float(cat.get_equipment_weight(prod)), 2),
                        })
            craftable_recipes.sort(key=lambda x: x["weight"], reverse=True)

        return {
            "active_bond_counts": dict(sorted(bond_counts.items(), key=lambda kv: kv[1], reverse=True)),
            "missing_role_types": missing_roles,
            "ml_shop_bonus_reference": shop_scores,
            "interest": interest_info,
            "shop_info": shop_info,
            "craftable_recipes": craftable_recipes[:10],
        }

    # ------------------------------------------------------------------
    # Action execution layer (Win32 SendInput / WindMouse / Kill-Switch)
    # ------------------------------------------------------------------
    def _resolve_target(self, handle_or_pos: Any) -> Optional[Dict[str, Any]]:
        if isinstance(handle_or_pos, str):
            key = handle_or_pos.strip().lower()
            if key in self._handle_targets:
                return self._handle_targets[key]
            # 容错简写：front / back 自动挑选首个空槽
            if key in ("front", "back"):
                prefix = f"{key}:"
                cands = [
                    v for k, v in self._handle_targets.items()
                    if k.startswith(prefix) and not v.get("occupied", False)
                ]
                if cands:
                    return cands[0]
                all_row = [v for k, v in self._handle_targets.items() if k.startswith(prefix)]
                return all_row[0] if all_row else None
        if isinstance(handle_or_pos, dict) and ("box" in handle_or_pos or "center" in handle_or_pos):
            return handle_or_pos
        return None

    def _resolution(self) -> Tuple[int, int]:
        if self._last_ctx is not None:
            return get_ctx_resolution(self._last_ctx)
        res = (self._last_snapshot or {}).get("resolution")
        if isinstance(res, list) and len(res) >= 2 and res[0] > 0 and res[1] > 0:
            return int(res[0]), int(res[1])
        return 1920, 1080

    def _with_dry_run(self, dry_run: Optional[bool]) -> bool:
        return self.dry_run if dry_run is None else bool(dry_run)

    def _recompute_in_action(self) -> bool:
        """基于最近一次感知上下文实时重算 `in_action`（不依赖可能为空的过期快照 hud）。

        出战守卫以 `btn_battle` 的实时 OCR 文本为准，结合 `is_btn_battle_in_action`
        判定是否处于敌方/我方行动中；无 `_last_ctx` 时回退快照 hud 值。
        """
        ctx = self._last_ctx
        if ctx is not None:
            dets = list(getattr(ctx, "detections", ()) or ())
            battle_dets = [d for d in dets if d.get("class_name") == "btn_battle"]
            if battle_dets:
                return any(is_btn_battle_in_action(b, ctx) for b in battle_dets)
        hud = (self._last_snapshot or {}).get("hud") or {}
        return bool(hud.get("in_action", False))

    def _has_live_frame_source(self) -> bool:
        return bool(
            self._capturer is not None
            or "_grab_live_frame" in self.__dict__
            or type(self)._grab_live_frame is not CurrencyWarsBridge._grab_live_frame
        )

    def _grab_post_drag_frame(self) -> Optional[np.ndarray]:
        if "_grab_live_frame" in self.__dict__ or type(self)._grab_live_frame is not CurrencyWarsBridge._grab_live_frame:
            try:
                res = self._grab_live_frame(timeout_s=0.35)
            except TypeError:
                res = self._grab_live_frame()
            frame = res[0] if isinstance(res, tuple) else res
            return frame if (frame is not None and getattr(frame, "size", 0) > 0) else None
        cap = self._capturer
        if cap is None:
            return None
        frame = None
        if getattr(cap, "is_running", False) and hasattr(cap, "get_latest_frame"):
            try:
                frame = cap.get_latest_frame(timeout=0.2)
            except TypeError:
                frame = cap.get_latest_frame()
        if (frame is None or getattr(frame, "size", 0) == 0) and hasattr(cap, "capture_single_frame"):
            frame = cap.capture_single_frame()
        if (frame is None or getattr(frame, "size", 0) == 0) and hasattr(cap, "get_latest_frame"):
            try:
                frame = cap.get_latest_frame(timeout=0.2)
            except TypeError:
                frame = cap.get_latest_frame()
        return frame if (frame is not None and getattr(frame, "size", 0) > 0) else None

    def _verify_drag_drop(
        self,
        act_kind: str,
        src: Dict[str, Any],
        dst: Optional[Dict[str, Any]],
        pre_ctx: Optional[PerceptionContext],
        *,
        settle_s: float = 0.08,
    ) -> bool:
        """非 dry_run 实机模式下做轻量局部槽位状态回读，确认拖拽确实落地。"""
        if not self._has_live_frame_source():
            return True
        if settle_s > 0.0:
            time.sleep(min(0.5, float(settle_s)))
        post_frame = self._grab_post_drag_frame()
        if post_frame is None:
            return True

        rec = self._recognizer
        if rec is not None:
            try:
                if hasattr(rec, "recognize"):
                    post_report = rec.recognize(post_frame, run_ocr=False, run_metric=True)
                else:
                    post_report = rec.process_and_identify(
                        post_frame, save_session=False, write_preview_file=False, render_annotations=False
                    )
                dets = list((post_report or {}).get("detections") or ())
            except Exception:
                dets = []

            if dets:
                alias_map = get_data_repository().get_json("character_alias.json", default={}) or {}
                season_mgr = get_season_manager()

                def _norm_role(raw_n: Any) -> str:
                    s = str(raw_n or "").strip()
                    if not s or s.lower() in ("empty", "none", "null", "空"):
                        return ""
                    mapped = alias_map.get(s) or alias_map.get(s.lower())
                    if mapped:
                        return str(mapped).strip()
                    if season_mgr:
                        res_n = season_mgr.resolve_character_name(s)
                        if res_n:
                            return str(res_n).strip()
                    return s

                def _find_nearest(pt: Any, classes: Tuple[str, ...], max_dist: float = 85.0) -> Optional[Dict[str, Any]]:
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        return None
                    tx, ty = float(pt[0]), float(pt[1])
                    best_d: Optional[Dict[str, Any]] = None
                    best_dist = float(max_dist) * float(max_dist)
                    for d in dets:
                        if d.get("class_name") not in classes:
                            continue
                        _b, c = normalize_box_center(d)
                        dx, dy = float(c[0]) - tx, float(c[1]) - ty
                        d2 = dx * dx + dy * dy
                        if d2 <= best_dist:
                            best_dist = d2
                            best_d = d
                    return best_d

                def _det_empty(d: Dict[str, Any]) -> bool:
                    rn = str(d.get("name") or "").strip()
                    return bool(d.get("is_empty", False)) or rn.lower() in ("", "empty", "none", "null", "空")

                src_name = _norm_role(src.get("name"))
                src_occ = bool(src.get("occupied", bool(src_name)))
                dst_name = _norm_role(dst.get("name")) if dst else ""
                dst_occ = bool(dst.get("occupied", bool(dst_name))) if dst else False

                if act_kind == "deploy":
                    src_det = _find_nearest(src.get("center"), ("slot_bench",))
                    dst_det = _find_nearest(dst.get("center") if dst else None, ("slot_front",))
                    if src_det is not None or dst_det is not None:
                        src_changed = False
                        if src_det is not None:
                            src_changed = _det_empty(src_det) or (bool(src_name) and _norm_role(src_det.get("name")) != src_name)
                        elif any(d.get("class_name") == "slot_bench" for d in dets):
                            src_changed = True
                        dst_changed = False
                        if dst_det is not None:
                            post_dst_empty = _det_empty(dst_det)
                            post_dst_name = _norm_role(dst_det.get("name"))
                            dst_changed = ((not dst_occ) and (not post_dst_empty)) or (
                                bool(src_name) and post_dst_name == src_name and post_dst_name != dst_name
                            )
                        return bool(src_changed or dst_changed)

                elif act_kind == "swap":
                    src_det = _find_nearest(src.get("center"), ("slot_front", "slot_bench"))
                    dst_det = _find_nearest(dst.get("center") if dst else None, ("slot_front", "slot_bench"))
                    if not (src_occ and dst_occ and src_name and src_name == dst_name):
                        if src_det is not None or dst_det is not None:
                            src_changed = False
                            if src_det is not None:
                                post_src_empty = _det_empty(src_det)
                                post_src_name = _norm_role(src_det.get("name"))
                                src_changed = (post_src_empty != (not src_occ)) or (src_occ and post_src_name != src_name)
                            dst_changed = False
                            if dst_det is not None:
                                post_dst_empty = _det_empty(dst_det)
                                post_dst_name = _norm_role(dst_det.get("name"))
                                dst_changed = (post_dst_empty != (not dst_occ)) or (dst_occ and post_dst_name != dst_name)
                            return bool(src_changed or dst_changed)

                elif act_kind == "sell":
                    src_det = _find_nearest(src.get("center"), ("slot_bench", "slot_front"))
                    if src_det is not None:
                        return bool(_det_empty(src_det) or (bool(src_name) and _norm_role(src_det.get("name")) != src_name))
                    if any(d.get("class_name") in ("slot_bench", "slot_front") for d in dets):
                        return True

                elif act_kind == "equip":
                    item_name = str(src.get("name") or "").strip()
                    sw, _sh = self._resolution()
                    right_x = int(max(1, sw) * GLOBAL_SETTINGS.equipment.right_zone_x_ratio)
                    pre_bag_cnt = sum(
                        1
                        for b in ((self._last_snapshot or {}).get("bag") or ())
                        if str(b.get("name") or "").strip() == item_name
                    )
                    post_bag_dets = [
                        d for d in dets
                        if d.get("class_name") == "slot_item"
                        and normalize_box_center(d)[1][0] >= right_x
                        and not _det_empty(d)
                    ]
                    src_det = _find_nearest(src.get("center"), ("slot_item",))
                    if src_det is not None or post_bag_dets or pre_bag_cnt > 0:
                        post_same_cnt = sum(1 for d in post_bag_dets if str(d.get("name") or "").strip() == item_name)
                        src_changed = (src_det is None) or _det_empty(src_det) or (str(src_det.get("name") or "").strip() != item_name)
                        count_dropped = pre_bag_cnt > 0 and post_same_cnt < pre_bag_cnt
                        return bool(src_changed or count_dropped)

        pre_frame = getattr(pre_ctx, "frame", None) if pre_ctx is not None else None
        return verify_local_slot_roi_changed(
            pre_frame,
            post_frame,
            src,
            None if act_kind == "sell" else dst,
        )

    def _check_foreground_for_live_input(self, act: str, eff_dry: bool) -> Optional[ActionResponse]:
        """实机键鼠下发前统一校验游戏窗口与前台焦点，杜绝前台守护静默丢弃动作。"""
        if eff_dry or not self.require_foreground or self.click_mode == ClickMode.BACKGROUND_MSG:
            return None
        hwnd = self._executor.get_game_hwnd()
        if not hwnd:
            return ActionResponse(
                ok=False,
                action=act,
                message="未找到《崩坏：星穹铁道》游戏窗口，已安全拦截操作",
                dry_run=eff_dry,
                skipped=True,
                reason="window_not_found",
            )
        if not self._executor.is_game_foreground(hwnd=hwnd):
            return ActionResponse(
                ok=False,
                action=act,
                message="游戏窗口未处于前台焦点，已安全拦截操作（请先调用 focus）",
                dry_run=eff_dry,
                skipped=True,
                reason="window_not_foreground",
            )
        return None

    def _normalize_skip_reason(self, reason: Any) -> str:
        r = str(reason or "").strip()
        if r == "foreground_mismatch":
            return "window_not_foreground"
        return r

    def execute(
        self,
        action: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        dry_run: Optional[bool] = None,
        observe_after: bool = False,
        observe_delay_s: float = 0.25,
        observe_with_hints: bool = False,
        observe_compact: bool = True,
        observe_fields: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """执行 Agent 下发的单条或批量语义化操作。"""
        act = str(action or "").strip().lower().replace("-", "_")
        p = dict(params or {})
        eff_dry = self._with_dry_run(dry_run)

        with self._lock:
            prev_dry = self._executor.dry_run
            self._executor.dry_run = eff_dry
            try:
                resp = self._dispatch_action_locked(act, p, eff_dry)
            except EmergencyAbortException as exc:
                resp = ActionResponse(
                    ok=False,
                    action=act,
                    message=f"触发物理应急熔断 (Shift+ESC/左上角): {exc}",
                    dry_run=eff_dry,
                    reason="emergency_abort",
                )
            except Exception as exc:
                resp = ActionResponse(
                    ok=False,
                    action=act,
                    message=f"动作执行异常: {exc}",
                    dry_run=eff_dry,
                    reason="exception",
                )
            finally:
                self._executor.dry_run = prev_dry

            if observe_after and resp.ok and act not in ("reset_match", "wait_until"):
                if not eff_dry:
                    time.sleep(max(0.05, min(2.0, float(observe_delay_s))))
                    resp.observation = self.observe(
                        with_hints=bool(observe_with_hints),
                        compact=bool(observe_compact),
                        fields=observe_fields,
                    )
                else:
                    resp.detail.setdefault("observe_after_skipped", "dry_run")
            return resp.to_dict()

    def _dispatch_action_locked(
        self,
        act: str,
        p: Dict[str, Any],
        eff_dry: bool,
        *,
        depth: int = 0,
    ) -> ActionResponse:
        cap_w, cap_h = self._resolution()
        ctx = self._last_ctx

        if act == "reset_match":
            self.ledger.reset_for_new_match()
            GLOBAL_MATCH_STATE.reset_for_new_match()
            if self._recognizer is not None:
                try:
                    from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

                    SlotMetricMatcher.reset_temporal_tracker(self._recognizer)
                except Exception:
                    pass
            self._handle_targets.clear()
            self._last_frame_thumb = None
            self._last_frame_dhash = ""
            self._last_diagnostics = None
            return ActionResponse(ok=True, action=act, message="已清空台账、时序锁与对局运行态", dry_run=eff_dry)

        if act == "wait":
            secs = max(0.05, min(5.0, float(p.get("seconds", p.get("sec", 0.3)))))
            if not eff_dry:
                time.sleep(secs)
            return ActionResponse(ok=True, action=act, message=f"等待 {secs:.2f}s", dry_run=eff_dry, detail={"seconds": secs})

        if act == "wait_until":
            until = str(p.get("until") or "ready").strip().lower()
            timeout_s = max(0.5, min(120.0, float(p.get("timeout_s", p.get("timeout", 45.0)))))
            poll_s = max(0.1, min(10.0, float(p.get("poll_interval_s", p.get("interval_s", 2.5)))))
            want_compact = bool(p.get("compact", True))
            want_hints = bool(p.get("with_hints", False))
            want_lite = bool(p.get("lite", False))
            want_fields = p.get("fields")
            if eff_dry:
                return ActionResponse(
                    ok=True,
                    action=act,
                    message=f"演练模式：模拟本地等待条件 until={until} (timeout={timeout_s:.1f}s)",
                    dry_run=eff_dry,
                    detail={"until": until, "timeout_s": timeout_s, "poll_interval_s": poll_s, "matched": True, "polls": 0},
                )

            initial_state = str(((self._last_snapshot or {}).get("state") or {}).get("id") or "")
            t_start = time.monotonic()
            deadline = t_start + timeout_s
            polls = 0
            last_snap: Optional[Dict[str, Any]] = None

            def _is_matched(snap: Dict[str, Any]) -> bool:
                if not snap or not snap.get("ok"):
                    return False
                sid = str((snap.get("state") or {}).get("id") or "")
                hud_d = snap.get("hud") or {}
                in_act = bool(hud_d.get("in_action", False))
                is_mod = bool(hud_d.get("is_modal", False))
                if until in ("in_action_false", "combat_end"):
                    return (not in_act) or is_mod
                if until == "modal":
                    return is_mod
                if until == "state_change":
                    return bool(sid) and sid != initial_state
                # default "ready": 弹窗出现，或非行动中且状态明确（可决策/可操作）
                return is_mod or ((not in_act) and sid not in ("", StateID.UNKNOWN.value))

            while True:
                polls += 1
                raw_snap = self.observe(compact=want_compact, with_hints=False, lite=False)
                last_snap = raw_snap
                if not raw_snap.get("ok"):
                    return ActionResponse(
                        ok=False,
                        action=act,
                        message=f"wait_until 观测失败: {raw_snap.get('error', '')}",
                        dry_run=eff_dry,
                        reason="observe_failed",
                        detail={"until": until, "polls": polls, "elapsed_s": round(time.monotonic() - t_start, 2)},
                        observation=raw_snap,
                    )
                if _is_matched(raw_snap):
                    final_obs = raw_snap
                    if want_hints and self._last_ctx is not None:
                        final_obs = self.observe(
                            compact=want_compact,
                            with_hints=True,
                            lite=want_lite,
                            fields=want_fields,
                        )
                    elif want_lite or want_fields:
                        final_obs = _apply_observe_projection(
                            self._last_snapshot or raw_snap,
                            compact=want_compact,
                            lite=want_lite,
                            fields=want_fields,
                            diagnostics_info=self._last_diagnostics,
                        )
                    elapsed = round(time.monotonic() - t_start, 2)
                    sid = str((final_obs.get("state") or {}).get("id") or "")
                    return ActionResponse(
                        ok=True,
                        action=act,
                        message=f"等待完成 ({until} -> {sid}, 耗时 {elapsed:.1f}s / {polls} 次检测)",
                        dry_run=eff_dry,
                        detail={"until": until, "polls": polls, "elapsed_s": elapsed, "matched": True, "state_id": sid},
                        observation=final_obs,
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                time.sleep(min(poll_s, remaining))

            elapsed = round(time.monotonic() - t_start, 2)
            out_obs = (
                _apply_observe_projection(
                    self._last_snapshot or last_snap,
                    compact=want_compact,
                    lite=want_lite,
                    fields=want_fields,
                    diagnostics_info=self._last_diagnostics,
                )
                if (last_snap is not None and (want_lite or want_fields))
                else last_snap
            )
            return ActionResponse(
                ok=False,
                action=act,
                message=f"等待超时 ({until}, {elapsed:.1f}s / {polls} 次检测)",
                dry_run=eff_dry,
                reason="timeout",
                detail={"until": until, "polls": polls, "elapsed_s": elapsed, "matched": False, "timed_out": True},
                observation=out_obs,
            )

        if act == "focus":
            if eff_dry:
                return ActionResponse(ok=True, action=act, message="演练模式：模拟聚焦游戏窗口", dry_run=eff_dry, detail={"dry_run": True})
            hwnd = self._executor.get_game_hwnd()
            if not hwnd:
                return ActionResponse(ok=False, action=act, message="未找到《崩坏：星穹铁道》游戏窗口", dry_run=eff_dry, reason="window_not_found")
            # ShowWindow(SW_RESTORE) + SetForegroundWindow + 前台回读
            focused = bool(self._executor.focus_window(hwnd=hwnd))
            fg = bool(self._executor.is_game_foreground(hwnd=hwnd))
            return ActionResponse(
                ok=focused,
                action=act,
                message="已聚焦游戏窗口" if focused else "聚焦游戏窗口失败",
                dry_run=eff_dry,
                detail={"hwnd": int(hwnd), "foreground": fg},
            )

        if act == "batch":
            if depth >= 1:
                return ActionResponse(ok=False, action=act, message="禁止在 batch 内再嵌套 batch", dry_run=eff_dry, reason="nested_batch_not_allowed")
            items = p.get("actions")
            if not isinstance(items, list) or not items:
                return ActionResponse(ok=False, action=act, message="batch 缺少非空 actions 列表", dry_run=eff_dry, reason="invalid_params")
            delay_s = max(0.0, min(2.0, float(p.get("delay_s", 0.22))))
            stop_on_err = bool(p.get("stop_on_error", True))
            results: List[Dict[str, Any]] = []
            all_ok = True
            for i, sub in enumerate(items):
                if not isinstance(sub, dict):
                    res = ActionResponse(ok=False, action="invalid", message="动作项必须为对象", dry_run=eff_dry).to_dict()
                else:
                    sub_act = str(sub.get("action") or sub.get("action_type") or "").strip().lower().replace("-", "_")
                    sub_params = sub.get("params") if isinstance(sub.get("params"), dict) else {
                        k: v for k, v in sub.items() if k not in ("action", "action_type", "dry_run")
                    }
                    res = self._dispatch_action_locked(sub_act, sub_params, eff_dry, depth=depth + 1).to_dict()
                results.append(res)
                if not res.get("ok", False):
                    all_ok = False
                    if stop_on_err:
                        break
                if i < len(items) - 1 and delay_s > 0.0 and not eff_dry:
                    time.sleep(delay_s)
            return ActionResponse(
                ok=all_ok,
                action=act,
                message=f"批量执行 {len(results)}/{len(items)} 步" + ("（全部成功）" if all_ok else "（存在失败步）"),
                dry_run=eff_dry,
                detail={"results": results},
                results=results,
                completed=len(results),
                total=len(items),
            )

        _HANDLE_ACTIONS = (
            "buy",
            "refresh",
            "buy_exp",
            "toggle_shop",
            "battle",
            "confirm",
            "pick_card",
            "deploy",
            "swap",
            "sell",
            "equip",
            "click_item",
            "pickup_mineral",
            "open_train_shop",
        )
        if act in _HANDLE_ACTIONS and not self._handle_targets and self._frame_seq == 0:
            return ActionResponse(
                ok=False,
                action=act,
                message=f"尚未执行 observe（句柄表为空），无法执行 {act}；请先调用 observe 构建语义句柄表",
                dry_run=eff_dry,
                reason="not_observed",
            )

        if act == "buy":
            handle = str(p.get("handle") or p.get("target") or p.get("from") or f"shop:{int(p.get('index', 0))}")
            target = self._resolve_target(handle)
            if not target:
                hud = (self._last_snapshot or {}).get("hud") or {}
                if bool(hud.get("is_modal", False)) and not bool(hud.get("shop_open", False)):
                    return ActionResponse(ok=False, action=act, message=f"当前处于弹窗界面（非商店），请改用 pick_card 选择 card:i 或 confirm 确认", dry_run=eff_dry, reason="modal_active")
                if not bool(hud.get("shop_open", False)):
                    return ActionResponse(ok=False, action=act, message=f"商店未展开，无法购买 {handle}（请先 toggle_shop 展开商店）", dry_run=eff_dry, reason="shop_closed")
                return ActionResponse(ok=False, action=act, message=f"未找到商店槽位 {handle}（请先 observe）", dry_run=eff_dry, reason="handle_not_found")
            if target.get("empty"):
                return ActionResponse(ok=False, action=act, message=f"商店槽位 {handle} 为空", dry_run=eff_dry, reason="slot_empty")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            if ok and not eff_dry:
                self.ledger.record_shop_buy(str(target.get("name") or ""), cost=int(target.get("cost") or 1))
            return ActionResponse(
                ok=ok,
                action=act,
                message=f"购买 {handle} 【{target.get('name') or '未知'}】",
                dry_run=eff_dry,
                reason="" if ok else "click_failed",
                detail={"handle": handle, "name": target.get("name"), "center": target.get("center")},
            )

        if act == "refresh":
            idx = int(p.get("index", 0))
            target = self._resolve_target(f"refresh:{idx}")
            if not target:
                return ActionResponse(ok=False, action=act, message=f"当前画面未检测到刷新按钮 refresh:{idx}", dry_run=eff_dry, reason="button_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            return ActionResponse(ok=ok, action=act, message=f"点击刷新按钮 refresh:{idx}", dry_run=eff_dry, reason="" if ok else "click_failed", detail={"target": target})

        if act == "buy_exp":
            target = self._resolve_target("btn:buy_exp")
            if not target:
                return ActionResponse(ok=False, action=act, message="当前画面未检测到购买经验按钮 btn:buy_exp", dry_run=eff_dry, reason="button_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            if ok and not eff_dry:
                self.ledger.current_gold = max(0, int(self.ledger.current_gold) - 4)
            return ActionResponse(ok=ok, action=act, message="点击购买经验", dry_run=eff_dry, reason="" if ok else "click_failed", detail={"target": target})

        if act == "toggle_shop":
            target = self._resolve_target("btn:gold")
            if not target:
                return ActionResponse(ok=False, action=act, message="当前画面未检测到金币按钮 btn:gold", dry_run=eff_dry, reason="button_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            return ActionResponse(ok=ok, action=act, message="点击金币开关商店", dry_run=eff_dry, reason="" if ok else "click_failed", detail={"target": target})

        if act == "battle":
            hud = (self._last_snapshot or {}).get("hud") or {}
            in_action = self._recompute_in_action()
            force = bool(p.get("force", False))
            # --force 仅在 dry_run 演练模式生效：实机模式（非 dry_run）始终强制执行 in_action 守卫，
            # 移除用 force=True 绕过对齐规范 §4.2.1「行动中禁出战」红线的后门。
            if in_action and (not force or not eff_dry):
                return ActionResponse(ok=False, action=act, message="当前处于敌方/我方行动中，已安全拦截出战点击", dry_run=eff_dry, skipped=True, reason="in_action")
            target = self._resolve_target("btn:battle")
            if not target:
                return ActionResponse(ok=False, action=act, message="当前画面未检测到出战按钮 btn:battle", dry_run=eff_dry, reason="button_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            if ok and not eff_dry:
                self.ledger.record_combat_started(str(hud.get("stage") or ""))
            return ActionResponse(ok=ok, action=act, message="点击出战", dry_run=eff_dry, reason="" if ok else "click_failed", detail={"target": target})

        if act == "confirm":
            target = self._resolve_target("btn:confirm")
            if not target:
                return ActionResponse(ok=False, action=act, message="当前画面未检测到确认按钮 btn:confirm", dry_run=eff_dry, reason="button_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            return ActionResponse(ok=ok, action=act, message=f"点击确认按钮【{target.get('ocr') or '确认'}】", dry_run=eff_dry, reason="" if ok else "click_failed", detail={"target": target})

        if act == "pick_card":
            handle = str(p.get("handle") or p.get("target") or p.get("card") or f"card:{int(p.get('index', 0))}")
            target = self._resolve_target(handle)
            if not target:
                return ActionResponse(ok=False, action=act, message=f"未找到选项卡 {handle}", dry_run=eff_dry, reason="handle_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok1 = click_target(self._executor, target, ctx=ctx)
            if not ok1:
                return ActionResponse(ok=False, action=act, message=f"点击选项卡 {handle} 失败", dry_run=eff_dry, reason="click_failed")
            want_confirm = bool(p.get("confirm", False))
            confirmed = False
            if want_confirm:
                cbtn = self._resolve_target("btn:confirm")
                delay_s = max(0.05, min(1.0, float(p.get("delay_s", 0.2))))
                if cbtn:
                    if not eff_dry:
                        time.sleep(delay_s)
                    confirmed = bool(click_target(self._executor, cbtn, ctx=ctx))
                elif not eff_dry and self._has_live_frame_source() and self._recognizer is not None:
                    # 某些弹窗（如投资策略/主角选择）需先点卡片才亮出「确认选择」按钮，按需补扫一帧
                    time.sleep(delay_s)
                    post_frame = self._grab_post_drag_frame()
                    if post_frame is not None:
                        try:
                            post_rep = self._recognizer.recognize(post_frame, run_ocr=True, run_metric=False)
                            post_ctx = PerceptionContext.from_recognizer_report(post_frame, post_rep)
                            post_cbtn = find_confirm_button_by_ocr(post_ctx) or find_modal_confirm_button(post_ctx)
                            if post_cbtn is not None:
                                _b, _c = normalize_box_center(post_cbtn)
                                confirmed = bool(
                                    click_target(self._executor, {"box": _b, "center": _c}, ctx=post_ctx)
                                )
                        except Exception:
                            pass
            return ActionResponse(
                ok=True,
                action=act,
                message=f"选择选项卡 {handle} 【{target.get('name') or target.get('ocr', '')[:20]}】" + (" 并点击确认" if confirmed else ""),
                dry_run=eff_dry,
                detail={"handle": handle, "confirmed": confirmed, "center": target.get("center")},
            )

        if act == "deploy":
            src_h = str(p.get("from") or p.get("handle") or p.get("target") or f"bench:{int(p.get('bench', 0))}")
            dst_h = str(p.get("to") or p.get("dst") or "front")
            src = self._resolve_target(src_h)
            dst = self._resolve_target(dst_h)
            if not src:
                return ActionResponse(ok=False, action=act, message=f"未找到源槽位 {src_h}", dry_run=eff_dry, reason="handle_not_found")
            if not dst:
                return ActionResponse(ok=False, action=act, message=f"未找到目标战场槽位 {dst_h}", dry_run=eff_dry, reason="handle_not_found")
            pos_warning = ""
            src_role_name = str(src.get("name") or "").strip()
            dst_handle_str = str(dst.get("handle") or dst_h).strip().lower()
            if src_role_name:
                try:
                    smgr = get_season_manager()
                    ch_cfg = smgr.get_character(src_role_name) if smgr else None
                    pm = str(getattr(getattr(ch_cfg, "position_mode", None), "value", getattr(ch_cfg, "position_mode", "")) or "").upper()
                    if pm == "FRONT_ONLY" and dst_handle_str.startswith("back"):
                        pos_warning = f"「{src_role_name}」为 FRONT_ONLY 角色，部署到后排会大幅降低战力"
                    elif pm == "BACK_ONLY" and dst_handle_str.startswith("front"):
                        pos_warning = f"「{src_role_name}」为 BACK_ONLY 角色，部署到前排会大幅降低战力"
                except Exception:
                    pass
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            drag_meta: Dict[str, Any] = {}
            readback_delay = float(p.get("readback_delay_s", 0.08))
            ok = drag_safe(
                self._executor,
                tuple(src["center"]),
                tuple(dst["center"]),
                cap_w,
                cap_h,
                verify_fn=lambda: self._verify_drag_drop("deploy", src, dst, ctx, settle_s=readback_delay),
                result_out=drag_meta,
            )
            if ok and not eff_dry:
                self.ledger.record_deploy(
                    str(src.get("name") or ""),
                    tuple(src["center"]),
                    tuple(dst["center"]),
                    is_replacement=bool(dst.get("occupied", False)),
                )
            reason = "" if ok else self._normalize_skip_reason(drag_meta.get("reason") or "drag_failed")
            detail_out: Dict[str, Any] = {"from": src.get("center"), "to": dst.get("center")}
            if pos_warning:
                detail_out["position_warning"] = pos_warning
            return ActionResponse(
                ok=ok,
                action=act,
                message=f"部署 {src_h}({src.get('name') or ''}) -> {dst.get('handle', dst_h)}" + ("（未落地已拦截脏台账）" if reason == "drag_no_drop" else ""),
                dry_run=eff_dry,
                reason=reason,
                detail=detail_out,
            )

        if act == "swap":
            a_h = str(p.get("a") or p.get("from") or p.get("src") or "")
            b_h = str(p.get("b") or p.get("to") or p.get("dst") or "")
            src = self._resolve_target(a_h)
            dst = self._resolve_target(b_h)
            if not src or not dst:
                return ActionResponse(ok=False, action=act, message=f"换位句柄无效: a={a_h}, b={b_h}", dry_run=eff_dry, reason="handle_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            drag_meta = {}
            readback_delay = float(p.get("readback_delay_s", 0.08))
            ok = drag_safe(
                self._executor,
                tuple(src["center"]),
                tuple(dst["center"]),
                cap_w,
                cap_h,
                verify_fn=lambda: self._verify_drag_drop("swap", src, dst, ctx, settle_s=readback_delay),
                result_out=drag_meta,
            )
            if ok and not eff_dry:
                self.ledger.record_field_swap(tuple(src["center"]), tuple(dst["center"]), role_name=str(src.get("name") or ""))
            reason = "" if ok else self._normalize_skip_reason(drag_meta.get("reason") or "drag_failed")
            return ActionResponse(
                ok=ok,
                action=act,
                message=f"换位 {a_h}({src.get('name') or ''}) <-> {b_h}({dst.get('name') or ''})" + ("（未落地已拦截脏台账）" if reason == "drag_no_drop" else ""),
                dry_run=eff_dry,
                reason=reason,
                detail={"from": src.get("center"), "to": dst.get("center")},
            )

        if act == "sell":
            target_h = str(
                p.get("target")
                or p.get("handle")
                or p.get("from")
                or (f"bench:{int(p['bench'])}" if "bench" in p and p["bench"] is not None else "")
            )
            src = self._resolve_target(target_h)
            if not src:
                return ActionResponse(ok=False, action=act, message=f"未找到出售目标槽位 {target_h}", dry_run=eff_dry, reason="handle_not_found")
            role_name = str(src.get("name") or "").strip()
            if role_name:
                try:
                    from core.decision.mechanics.traits import get_trait_registry

                    if get_trait_registry().is_protected_from_sell(role_name):
                        return ActionResponse(ok=False, action=act, message=f"「{role_name}」受不可卖保护，已拦截出售", dry_run=eff_dry, skipped=True, reason="protected_unit")
                except Exception:
                    pass
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            sell_pos = resolve_sell_anchor(ctx)
            drag_meta = {}
            readback_delay = float(p.get("readback_delay_s", 0.08))
            ok = drag_safe(
                self._executor,
                tuple(src["center"]),
                sell_pos,
                cap_w,
                cap_h,
                verify_fn=lambda: self._verify_drag_drop("sell", src, {"center": list(sell_pos)}, ctx, settle_s=readback_delay),
                result_out=drag_meta,
            )
            if ok and not eff_dry:
                self.ledger.record_shop_sell(str(src.get("name") or ""), tuple(src["center"]))
            reason = "" if ok else self._normalize_skip_reason(drag_meta.get("reason") or "drag_failed")
            return ActionResponse(
                ok=ok,
                action=act,
                message=f"出售 {target_h}({src.get('name') or ''})" + ("（未落地已拦截脏台账）" if reason == "drag_no_drop" else ""),
                dry_run=eff_dry,
                reason=reason,
                detail={"from": src.get("center"), "to": list(sell_pos)},
            )

        if act == "equip":
            bag_h = str(p.get("from") or p.get("handle") or p.get("item") or f"bag:{int(p.get('bag', 0))}")
            dst_h = str(p.get("to") or p.get("target") or p.get("dst") or "")
            src = self._resolve_target(bag_h)
            dst = self._resolve_target(dst_h)
            if not src or not dst:
                return ActionResponse(ok=False, action=act, message=f"穿戴装备句柄无效: from={bag_h}, to={dst_h}", dry_run=eff_dry, reason="handle_not_found")
            item_name = str(src.get("name") or "").strip()
            role_name = str(dst.get("name") or "").strip()
            equipped_items = list(dst.get("items") or [])
            em = self._ensure_equip_manager()
            # 复用内置引擎同源规则守卫：随便骰子 / 随便骰子·特权 仅能穿戴给 0 件装备的角色（含散件合成路径）。
            if not em.can_equip_item_on_role(item_name, role_name, equipped_items=equipped_items):
                if em.requires_empty_equipment_slots(item_name) or em.slot_has_all_slot_item(equipped_items):
                    return ActionResponse(ok=False, action=act, message=f"「{item_name}」仅能穿戴给 0 件装备的角色（随便骰子零装备铁律）", dry_run=eff_dry, skipped=True, reason="slot_not_empty")
                return ActionResponse(ok=False, action=act, message=f"「{item_name}」不适用于角色「{role_name}」", dry_run=eff_dry, skipped=True, reason="equip_not_allowed")
            if len(equipped_items) > 1 and em.is_basic_item(item_name):
                for existing_eq in equipped_items:
                    if em.is_basic_item(existing_eq):
                        product = em.synthesize_items(item_name, existing_eq)
                        if product and em.requires_empty_equipment_slots(product):
                            return ActionResponse(
                                ok=False,
                                action=act,
                                message=f"「{item_name}」与已有「{existing_eq}」将合成「{product}」，该装备要求角色装备槽为空（随便骰子零装备铁律）",
                                dry_run=eff_dry,
                                skipped=True,
                                reason="slot_not_empty",
                            )
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            drag_meta = {}
            readback_delay = float(p.get("readback_delay_s", 0.08))
            ok = drag_safe(
                self._executor,
                tuple(src["center"]),
                tuple(dst["center"]),
                cap_w,
                cap_h,
                verify_fn=lambda: self._verify_drag_drop("equip", src, dst, ctx, settle_s=readback_delay),
                result_out=drag_meta,
            )
            reason = "" if ok else self._normalize_skip_reason(drag_meta.get("reason") or "drag_failed")
            return ActionResponse(
                ok=ok,
                action=act,
                message=f"拖拽 {bag_h}【{src.get('name') or ''}】-> {dst_h}【{dst.get('name') or ''}】" + ("（未落地已拦截脏台账）" if reason == "drag_no_drop" else ""),
                dry_run=eff_dry,
                reason=reason,
                detail={"item": src.get("name"), "target_role": dst.get("name"), "from": src.get("center"), "to": dst.get("center")},
            )

        if act == "click_item":
            target_h = str(
                p.get("target")
                or p.get("handle")
                or p.get("from")
                or (f"bench:{int(p['bench'])}" if "bench" in p and p["bench"] is not None else f"bag:{int(p.get('bag', 0))}")
            )
            target = self._resolve_target(target_h)
            if not target:
                return ActionResponse(ok=False, action=act, message=f"未找到特殊物品槽位 {target_h}", dry_run=eff_dry, reason="handle_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            return ActionResponse(
                ok=ok,
                action=act,
                message=f"点击开启特殊物品 {target_h}【{target.get('name') or ''}】",
                dry_run=eff_dry,
                reason="" if ok else "click_failed",
                detail={"handle": target_h, "name": target.get("name"), "center": target.get("center")},
            )

        if act == "pickup_mineral":
            target_h = str(p.get("handle") or p.get("target") or f"mineral:{int(p.get('index', 0))}")
            target = self._resolve_target(target_h)
            if not target:
                return ActionResponse(ok=False, action=act, message=f"当前画面未检测到掉落晶矿 {target_h}", dry_run=eff_dry, reason="handle_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            return ActionResponse(ok=ok, action=act, message=f"拾取晶矿 {target_h}", dry_run=eff_dry, reason="" if ok else "click_failed", detail={"center": target.get("center")})

        if act == "open_train_shop":
            target = self._resolve_target("btn:special_shop")
            if not target:
                return ActionResponse(ok=False, action=act, message="当前画面未检测到列车商店入口 btn:special_shop", dry_run=eff_dry, reason="button_not_found")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            ok = click_target(self._executor, target, ctx=ctx)
            return ActionResponse(ok=ok, action=act, message="点击打开列车商店", dry_run=eff_dry, reason="" if ok else "click_failed", detail={"target": target})

        if act == "safe_exit":
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            rx, ry = getattr(GLOBAL_SETTINGS.ui, "bench_zone_sell_left", (0.0475, 0.85))
            ax, ay = get_anchor_pos((float(rx), float(ry)), cap_w, cap_h)
            px = max(4, int(ax))
            py = max(4, int(ay))
            target = {"center": (px, py), "box": [px - 12, py - 12, px + 12, py + 12]}
            ok = click_target(self._executor, target, ctx=ctx)
            return ActionResponse(ok=ok, action=act, message=f"点击安全空位 ({px}, {py}) 退出弹窗", dry_run=eff_dry, reason="" if ok else "click_failed", detail={"center": [px, py]})

        if act == "click":
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            if "box" in p and isinstance(p["box"], (list, tuple)) and len(p["box"]) >= 4:
                box = [float(v) for v in p["box"][:4]]
                if bool(p.get("normalized", False)):
                    box = [float(v) for v in normalized_box_to_pixels(box, cap_w, cap_h)]
                rec = self._executor.click_box(box, cap_w=cap_w, cap_h=cap_h)
                skipped = bool(rec.get("skipped", False))
                return ActionResponse(ok=not skipped, action=act, message=f"区域点击 {box}", dry_run=eff_dry, skipped=skipped, reason=self._normalize_skip_reason(rec.get("reason")), detail={"record": rec})
            if "x" not in p or "y" not in p:
                return ActionResponse(ok=False, action=act, message="click 需要 x, y 或 box 参数", dry_run=eff_dry, reason="invalid_params")
            x, y = float(p["x"]), float(p["y"])
            if bool(p.get("normalized", False)):
                px, py = get_anchor_pos((x, y), cap_w, cap_h)
                x, y = float(px), float(py)
            rec = self._executor.click(int(round(x)), int(round(y)), is_capture_coords=True, cap_w=cap_w, cap_h=cap_h)
            skipped = bool(rec.get("skipped", False))
            return ActionResponse(ok=not skipped, action=act, message=f"点击 ({int(round(x))}, {int(round(y))})", dry_run=eff_dry, skipped=skipped, reason=self._normalize_skip_reason(rec.get("reason")), detail={"record": rec})

        if act == "drag":
            for k in ("x1", "y1", "x2", "y2"):
                if k not in p:
                    return ActionResponse(ok=False, action=act, message="drag 需要 x1, y1, x2, y2 参数", dry_run=eff_dry, reason="invalid_params")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            x1, y1, x2, y2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
            if bool(p.get("normalized", False)):
                px1, py1 = get_anchor_pos((x1, y1), cap_w, cap_h)
                px2, py2 = get_anchor_pos((x2, y2), cap_w, cap_h)
                x1, y1, x2, y2 = float(px1), float(py1), float(px2), float(py2)
            drag_meta = {}
            ok = drag_safe(self._executor, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), cap_w, cap_h, result_out=drag_meta)
            reason = "" if ok else self._normalize_skip_reason(drag_meta.get("reason") or "drag_failed")
            return ActionResponse(ok=ok, action=act, message=f"拖拽 ({int(round(x1))},{int(round(y1))}) -> ({int(round(x2))},{int(round(y2))})", dry_run=eff_dry, reason=reason)

        if act == "key":
            raw_k = str(p.get("key") or "").strip().lower()
            vk = _KEY_VK_MAP.get(raw_k)
            if vk is None:
                try:
                    vk = int(raw_k, 0)
                except ValueError:
                    return ActionResponse(ok=False, action=act, message=f"不支持的按键: {raw_k}", dry_run=eff_dry, reason="invalid_key")
            fg_block = self._check_foreground_for_live_input(act, eff_dry)
            if fg_block is not None:
                return fg_block
            rec = self._executor.press_key(vk)
            skipped = bool(rec.get("skipped", False))
            return ActionResponse(ok=not skipped, action=act, message=f"按键 {raw_k} (vk=0x{vk:X})", dry_run=eff_dry, skipped=skipped, reason=self._normalize_skip_reason(rec.get("reason")), detail={"vk": vk})

        return ActionResponse(ok=False, action=act, message=f"未知动作类型: {act}", dry_run=eff_dry, reason="unknown_action")

    # ------------------------------------------------------------------
    # Read-only Season SSOT Knowledge Queries (for Agent decision brain)
    # ------------------------------------------------------------------
    def query(
        self,
        kind: str,
        *,
        name: str = "",
        bond: str = "",
        limit: int = 10,
    ) -> Dict[str, Any]:
        """只读查询赛季 SSOT 角色/羁绊/装备/合成树/官方攻略，供外部决策 Agent 参考。"""
        k = str(kind or "").strip().lower()
        mgr = get_season_manager()
        repo = get_data_repository()
        cat = self._ensure_equip_catalog()

        if k == "summary":
            return {
                "ok": True,
                "season": getattr(mgr, "season_id", "season_2"),
                "characters_count": len(getattr(mgr, "characters", {}) or {}),
                "bonds_count": len(getattr(mgr, "bonds", {}) or {}),
                "equipment_count": len(getattr(mgr, "equipment", {}) or {}),
                "recipes_count": len(cat.advanced_to_components),
            }

        if k == "role":
            q_name = str(name or "").strip()
            q_bond = str(bond or "").strip()
            role_cls = repo.get_json("role_classifications.json", default={}) or {}
            all_chars = getattr(mgr, "characters", {}) or {}
            if not q_name:
                listed: List[Dict[str, Any]] = []
                for cname, ch_obj in all_chars.items():
                    bl = list(getattr(ch_obj, "multi_bonds", ()) or ())
                    indep = getattr(ch_obj, "independent_bond", None)
                    if indep and indep not in bl:
                        bl.append(str(indep))
                    if q_bond and q_bond not in bl:
                        continue
                    pm = getattr(ch_obj, "position_mode", None)
                    listed.append({
                        "name": ch_obj.name,
                        "cost": int(ch_obj.cost),
                        "bonds": bl,
                        "position": str(getattr(pm, "value", pm or "DUAL_ROLE")),
                        "role_types": role_cls.get(ch_obj.name) or [],
                    })
                listed.sort(key=lambda x: (x["cost"], x["name"]))
                return {"ok": True, "count": len(listed), "roles": listed[: max(1, int(limit))]}

            std = mgr.resolve_character_name(q_name) or q_name
            ch = mgr.get_character(std)
            if ch is None:
                cands = list(all_chars.keys())
                sub_hits = [c for c in cands if q_name.lower() in c.lower()]
                if len(sub_hits) == 1:
                    ch = mgr.get_character(sub_hits[0])
                else:
                    sugg = sub_hits[:5] or difflib.get_close_matches(q_name, cands, n=5, cutoff=0.35)
                    return {"ok": False, "error": f"未找到角色: {q_name}", "suggestions": sugg}
            bonds_list = list(getattr(ch, "multi_bonds", ()) or ())
            indep = getattr(ch, "independent_bond", None)
            if indep and indep not in bonds_list:
                bonds_list.append(str(indep))
            pos_mode = getattr(ch, "position_mode", None)
            pos_str = str(getattr(pos_mode, "value", pos_mode or "DUAL_ROLE"))
            return {
                "ok": True,
                "role": {
                    "name": ch.name,
                    "cost": int(ch.cost),
                    "bonds": bonds_list,
                    "position": pos_str,
                    "is_core_carry": bool(getattr(ch, "is_core_carry", False)),
                    "role_types": role_cls.get(ch.name) or [],
                    "optimal_equipments": cat.get_character_optimal_equipments(ch.name),
                    "official_recommended_items": cat.get_official_recommended_items(ch.name)[:8],
                },
            }

        if k == "bond":
            raw_bonds = repo.get_json("bonds.json", default=[])
            target = str(name or bond).strip()
            bond_cls = repo.get_json("bond_classifications.json", default={}) or {}
            bond_entries = [e for e in (raw_bonds if isinstance(raw_bonds, list) else []) if isinstance(e, dict) and e.get("name")]
            if not target:
                summary_bonds = [
                    {
                        "name": str(e["name"]).strip(),
                        "breakpoints": list(e.get("breakpoints") or []),
                        "classification": bond_cls.get(str(e["name"]).strip()) or [],
                        "member_count": len(e.get("characters") or []),
                    }
                    for e in bond_entries
                ]
                return {"ok": True, "count": len(summary_bonds), "bonds": summary_bonds}

            matched_entry = next((e for e in bond_entries if str(e.get("name") or "").strip() == target), None)
            if matched_entry is None:
                sub_entries = [e for e in bond_entries if target.lower() in str(e.get("name") or "").strip().lower()]
                if len(sub_entries) == 1:
                    matched_entry = sub_entries[0]
                else:
                    all_bnames = [str(e.get("name") or "").strip() for e in bond_entries]
                    sugg = [str(e["name"]).strip() for e in sub_entries[:5]] or difflib.get_close_matches(target, all_bnames, n=5, cutoff=0.35)
                    return {"ok": False, "error": f"未找到羁绊: {target}", "suggestions": sugg}

            bname = str(matched_entry.get("name") or "").strip()
            return {
                "ok": True,
                "bond": {
                    "name": bname,
                    "breakpoints": list(matched_entry.get("breakpoints") or []),
                    "classification": bond_cls.get(bname) or [],
                    "members": [
                        {"name": m.get("name"), "cost": m.get("cost")}
                        for m in (matched_entry.get("characters") or [])
                        if isinstance(m, dict)
                    ],
                },
            }

        if k == "item":
            raw_q = str(name or "").strip()
            known_items: set = (
                set(cat.basic_items)
                | set(cat.advanced_items)
                | set(cat.equipment_weights.keys())
                | set(cat.advanced_to_components.keys())
                | set(cat.codex_item_to_roles.keys())
                | set((getattr(mgr, "equipment", {}) or {}).keys())
            )
            raw_eq_list = repo.get_json("equipment.json", default=[])
            eq_meta_map: Dict[str, Dict[str, Any]] = {}
            if isinstance(raw_eq_list, list):
                for entry in raw_eq_list:
                    if isinstance(entry, dict) and entry.get("name"):
                        en = str(entry["name"]).strip()
                        eq_meta_map[en] = entry
                        known_items.add(en)

            std = cat.resolve_equipment_name(raw_q) or raw_q
            if not raw_q or (std not in known_items and not is_clickable_special_item(std)):
                cands = sorted(known_items)
                sub_hits = [c for c in cands if raw_q and raw_q.lower() in c.lower()]
                if len(sub_hits) == 1:
                    std = sub_hits[0]
                else:
                    sugg = sub_hits[:5] or (difflib.get_close_matches(raw_q, cands, n=5, cutoff=0.35) if raw_q else cands[:10])
                    return {"ok": False, "error": f"未找到装备: {raw_q}", "suggestions": sugg}

            comps = cat.get_advanced_item_components(std)
            is_basic = cat.is_basic_item(std)
            meta = eq_meta_map.get(std) or {}
            effect_txt = str(meta.get("description") or "").strip()[:140]
            source_txt = str(meta.get("source") or "").strip()
            category_txt = str(meta.get("category") or "").strip()

            item_payload: Dict[str, Any] = {
                "name": std,
                "kind": get_item_kind(std),
                "category": category_txt or None,
                "effect": effect_txt or None,
                "source": source_txt or None,
                "weight": cat.get_equipment_weight(std),
                "is_basic": is_basic,
                "components": list(comps) if comps else None,
                "recommended_characters": cat.get_official_recommended_roles(std)[:10],
                "role_constraints": get_equipment_role_constraints(std),
            }
            if is_basic:
                builds: List[Dict[str, Any]] = []
                for adv, cs in cat.advanced_to_components.items():
                    if std in cs:
                        other = cs[1] if cs[0] == std else cs[0]
                        builds.append({
                            "advanced": adv,
                            "partner": other,
                            "weight": round(float(cat.get_equipment_weight(adv)), 2),
                            "recommended_characters": cat.get_official_recommended_roles(adv)[:3],
                        })
                builds.sort(key=lambda x: x["weight"], reverse=True)
                item_payload["builds_into"] = builds[: max(1, int(limit))]
            return {"ok": True, "item": item_payload}

        if k == "recipe":
            q = cat.resolve_equipment_name(name) or name
            if not q:
                return {"ok": True, "recipes": {adv: list(cs) for adv, cs in list(cat.advanced_to_components.items())[: max(1, int(limit))]}}
            comps = cat.get_advanced_item_components(q)
            if comps:
                return {"ok": True, "advanced": q, "components": list(comps)}
            # 按散件反查可合成成装
            matches = [
                {"advanced": adv, "components": list(cs), "weight": cat.get_equipment_weight(adv)}
                for adv, cs in cat.advanced_to_components.items()
                if q in cs
            ]
            matches.sort(key=lambda x: x["weight"], reverse=True)
            return {"ok": True, "component": q, "builds_into": matches[: max(1, int(limit))]}

        if k == "guides":
            from core.ml.dataset_builder import is_achievement_farm_guide
            from core.ml.schema import load_lineup_records_jsonl

            guides_p = Path(get_data_dir()) / "ml" / "official_curated_lineups.jsonl"
            cache_key = str(guides_p)
            mtime_ns = guides_p.stat().st_mtime_ns if guides_p.is_file() else -1
            if self._guides_cache is not None and self._guides_cache[0] == cache_key and self._guides_cache[1] == mtime_ns:
                all_recs = self._guides_cache[2]
            else:
                all_recs = [g for g in load_lineup_records_jsonl(guides_p) if not is_achievement_farm_guide(g)]
                self._guides_cache = (cache_key, mtime_ns, all_recs)
            recs = list(all_recs)
            tb = str(bond or name).strip()
            if tb:
                recs = [
                    g for g in recs
                    if tb in (g.main_bond or "") or tb in (g.title or "") or tb in (g.main_carries or ()) or tb in (g.roles or ())
                ]
            recs.sort(key=lambda g: float(g.quality_weight or 0.0), reverse=True)
            out = [
                {
                    "id": g.post_id,
                    "title": g.title,
                    "main_bond": g.main_bond,
                    "support_bond": g.support_bond,
                    "main_carries": list(g.main_carries or []),
                    "early_roles": list(g.get_stage_roles(1)),
                    "mid_roles": list(g.get_stage_roles(2)),
                    "final_roles": list(g.get_stage_roles(3)),
                    "equip_priority": list(g.core_equipments or [])[:6],
                    "quality_weight": round(float(g.quality_weight or 0.0), 2),
                }
                for g in recs[: max(1, int(limit))]
            ]
            return {"ok": True, "count": len(out), "guides": out}

        if k == "kb":
            from core.agent_bridge.coach_monitor import query_s2_knowledge_base

            return query_s2_knowledge_base(section=str(name or bond or "").strip())

        if k == "dossier":
            from core.agent_bridge.coach_monitor import query_carry_dossier

            return query_carry_dossier(name=str(name or bond or "").strip())

        if k in ("blackbox_stats", "blackbox-stats", "stats"):
            from core.agent_bridge.coach_monitor import compute_blackbox_empirical_stats

            return compute_blackbox_empirical_stats()

        return {
            "ok": False,
            "error": f"未知查询类型: {kind}（支持 summary/role/bond/item/recipe/guides/kb/dossier/blackbox_stats）",
        }

    # ------------------------------------------------------------------
    # Plan B+A Multimodal LLM Coach & Monitor API
    # ------------------------------------------------------------------
    def coach(
        self,
        command: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """多模态 LLM 监考与实时战略指导入口（不修改 YOLO，复用清洗日志 + 里程碑清晰截图 + 跨局黑箱经验库）。"""
        from core.agent_bridge.coach_monitor import (
            apply_coach_guidance_to_policy,
            clear_coach_guidance,
            compute_blackbox_empirical_stats,
            get_milestone_recorder,
            list_recent_milestones,
            read_clean_strategic_logs,
            read_coach_guidance,
            record_coach_match,
            write_coach_guidance,
        )

        cmd = str(command or "").strip().lower().replace("-", "_")
        p = dict(params or {})

        if cmd == "poll":
            match_id = str(p.get("match_id") or "").strip()
            since_seq = int(p.get("since_seq", 0) or 0)
            since_offset = int(p.get("since_offset", 0) or 0)
            log_limit = max(1, min(200, int(p.get("limit", p.get("log_limit", 60)) or 60)))
            log_path = p.get("log_path")
            milestones = list_recent_milestones(match_id=match_id, since_seq=since_seq)
            logs = read_clean_strategic_logs(
                log_path=Path(log_path) if log_path else None,
                since_offset=since_offset,
                limit=log_limit,
            )
            stats = compute_blackbox_empirical_stats()
            return {
                "ok": True,
                "match_id": milestones.get("match_id", ""),
                "active_guidance": read_coach_guidance(),
                "milestones": milestones,
                "strategic_logs": logs,
                "blackbox_overview": {
                    "total_matches": stats.get("total_matches", 0),
                    "overall": stats.get("overall", {}),
                    "top_failure_causes": stats.get("top_failure_causes", {}),
                },
            }

        if cmd == "capture_milestone":
            tag = str(p.get("tag") or "manual_vlm").strip() or "manual_vlm"
            reason = str(p.get("reason") or f"LLM 主动按需抓拍 ({tag})").strip()
            match_id = str(p.get("match_id") or "").strip()
            stage = str(p.get("stage") or "").strip()
            state_id = str(p.get("state_id") or "manual").strip()
            hp = p.get("hp")
            image_path = str(p.get("image_path") or "").strip()
            frame: Optional[np.ndarray] = None
            source = "live"
            if image_path:
                img_p = Path(image_path)
                if not img_p.is_file():
                    return {"ok": False, "error": f"图片不存在: {image_path}"}
                arr = np.fromfile(str(img_p), dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                source = f"file:{img_p}"
            else:
                frame, source = self._grab_live_frame()
            if frame is None:
                return {"ok": False, "error": f"未能捕获画面 ({source})", "source": source}
            rec = get_milestone_recorder()
            entry = rec.capture_explicit(
                frame,
                tag=tag,
                match_id=match_id,
                state_id=state_id,
                stage=stage,
                hp=int(hp) if hp is not None else None,
                reason=reason,
                allow_duplicate=True,
            )
            if not entry:
                return {"ok": False, "error": "里程碑 JPEG 编码失败", "source": source}
            return {"ok": True, "source": source, "entry": entry}

        if cmd == "guide":
            saved = write_coach_guidance(p)
            applied = {"applied": False}
            if self._policy_engine_hint is not None:
                applied = apply_coach_guidance_to_policy(self._policy_engine_hint, saved.get("guidance"))
            return {**saved, "bridge_policy_applied": applied}

        if cmd == "clear_guidance":
            res = clear_coach_guidance()
            if self._policy_engine_hint is not None:
                apply_coach_guidance_to_policy(self._policy_engine_hint, {"active": False})
            return res

        if cmd == "record_match":
            return record_coach_match(p)

        if cmd == "stats":
            return compute_blackbox_empirical_stats()

        return {
            "ok": False,
            "error": f"未知 coach 子命令: {command}（支持 poll/capture_milestone/guide/clear_guidance/record_match/stats）",
        }


__all__ = ["CurrencyWarsBridge"]
