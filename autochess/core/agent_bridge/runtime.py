# -*- coding: utf-8 -*-
"""runtime.py - 货币战争「视觉感知 + 拟人操控 + 赛季知识库」统一桥接运行时。

- observe()：截屏/读图 -> YOLO+ArcFace+DeepMetric+OCR -> 结构化 JSON + 语义句柄表
- execute()：按语义句柄或坐标执行 Win32 拟人键鼠操作（前台守护、Kill-Switch 熔断、台账同步）
- query()  ：只读查询赛季角色/羁绊/装备配方/官方攻略等静态知识
- coach()  ：多模态 LLM 监考与战略指导（跨局经验、里程碑截图、黑箱统计）
"""
from __future__ import annotations

import difflib
import logging
import math
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.agent_bridge.protocol import ( ActionResponse, LITE_OBSERVE_FIELDS, ObservationSnapshot, normalize_box_center, project_snapshot_dict,
)
from core.decision.board_ledger import BoardLedger, count_effective_population
from core.decision.mechanics.equipment_catalog import ( EquipmentCatalog, get_equipment_role_constraints, get_item_kind, is_clickable_special_item,
)
from core.decision.placement_engine import PlacementManager  # noqa: F401  (对外保留导入路径)
from core.decision.rules.shop_rules import resolve_sell_anchor
from core.infra.action import ( ActionExecutor, ClickMode, EmergencyAbortException, VK_ESCAPE, VK_RETURN, VK_SPACE, VK_V,
)
from core.infra.capture import get_shared_capture
from core.infra.config import get_data_dir
from core.infra.elevation import check_uipi_compatibility, dpi_awareness_state, is_admin
from core.infra.geometry import get_anchor_pos, normalized_box_to_pixels
from core.season.fuzzy_matcher import extract_stage_code
from core.season.manager import get_season_manager
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS, extract_slot_role_name
from core.state_machine._scorer.types import is_boss_preview_card
from core.state_machine.base import StateID
from core.state_machine.match_quota import MatchQuotaTracker, find_lobby_start_button
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.modals.base import find_modal_confirm_button, resolve_card_option_text
from core.state_machine.nodes.modals.train_shop import ( SHOP_SURFACE_REGULAR, SHOP_SURFACE_TRAIN, classify_shop_surface, read_trailblaze_power,
)
from core.state_machine.scorer import MultiModalScorer
from core.state_machine.subtasks import ( click_target, drag_safe, extract_detection_ocr_text, extract_slots_ocr_if_needed,
    find_confirm_button_by_ocr, get_ctx_resolution, is_btn_battle_in_action, )
from core.state_machine.subtasks.interaction import verify_local_slot_roi_changed

logger = logging.getLogger("AgentBridge")

_KEY_VK_MAP: Dict[str, int] = { "v": VK_V, "esc": VK_ESCAPE, "escape": VK_ESCAPE, "space": VK_SPACE, "enter": VK_RETURN,
    "return": VK_RETURN, "f": 0x46, "d": 0x44, "e": 0x45, "q": 0x51, "r": 0x52, "w": 0x57, "a": 0x41, "s": 0x53, "tab": 0x09,
}

#: 文本优先快照的 OCR 文本截断上限（过短会让 Agent 读不全卡面/商店信息）
CARD_OCR_MAX_CHARS = 500
SHOP_OCR_MAX_CHARS = 240
OCR_SUMMARY_MAX_CHARS = 1600

_SUPPORTED_QUERY_KINDS: Tuple[str, ...] = ( "summary", "role", "bond", "item", "recipe", "guides", "kb", "dossier", "blackbox_stats",
    "strategy", "environment", "halo", "boss", "affix", "partner", "special_rules", "lessons", "prior", )
_EXTENDED_QUERY_KINDS: Tuple[str, ...] = ( "strategy", "environment", "halo", "boss", "affix", "partner", "special_rules", "prior",
)
_KW_SPLIT_RE = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』/|]+")


def _coerce_seconds(value: Any, default: float, lo: float, hi: float) -> Optional[float]:
    """把外部传入的秒数归一：None/空串走默认值；非有限数字返回 None（调用方转 invalid_params）。
    合法数字夹取到 [lo, hi]，绝不因 None 触发 TypeError 让后端 500。"""
    if value is None:
        return float(default)
    if isinstance(value, bool):  # JSON true/false 不是合法秒数
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return float(default)
        value = text
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return max(float(lo), min(float(hi), num))


def _coerce_int(value: Any, default: int, lo: Optional[int] = None, hi: Optional[int] = None) -> Optional[int]:
    if value is None:
        return int(default)
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return int(default)
        value = text
    try:
        if isinstance(value, float) and not value.is_integer():
            return None
        num = int(value)
    except (TypeError, ValueError):
        return None
    if lo is not None:
        num = max(int(lo), num)
    if hi is not None:
        num = min(int(hi), num)
    return num


def _resolve_safe_bridge_path(raw_path: Any) -> Tuple[Optional[Path], Optional[str]]:
    raw = str(raw_path or "").strip()
    if not raw:
        return None, None
    from core.infra.config import get_project_root
    proj_root = Path(get_project_root()).resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    cand = Path(raw).expanduser()
    if not cand.is_absolute():
        cand = proj_root / cand
    try:
        resolved = cand.resolve()
    except (OSError, RuntimeError):
        return None, "path_outside_project"
    if resolved.is_relative_to(proj_root) or resolved.is_relative_to(tmp_root):
        return resolved, None
    return None, "path_outside_project"


def _norm_kw(text: Any) -> str:
    """关键词归一化（去空白/标点/分隔符并小写），供 SSOT 只读模糊过滤。"""
    return _KW_SPLIT_RE.sub("", str(text or "")).strip().lower()


def _kw_hit(needle: str, *haystacks: Any) -> bool:
    """归一化子串命中判定；needle 为空视为全命中（列出全部）。"""
    n = _norm_kw(needle)
    if not n:
        return True
    for hay in haystacks:
        if hay is None:
            continue
        if isinstance(hay, (list, tuple, set, frozenset)):
            if any(_kw_hit(needle, x) for x in hay):
                return True
            continue
        h = _norm_kw(hay)
        if h and n in h:
            return True
    return False


def _parse_recipe_source(raw_source: Any) -> List[List[str]]:
    """把 source 文本（如 蓝钻 / 红钻 + 垃圾袋）解析为原料对列表。"""
    text = str(raw_source or "").strip()
    if not text or "+" not in text:
        return []
    left, right = text.split("+", 1)
    out: List[List[str]] = []
    for a in [x.strip() for x in left.split("/") if x.strip()]:
        for b in [x.strip() for x in right.split("/") if x.strip()]:
            if [a, b] not in out:
                out.append([a, b])
    return out


def _sorted_by_weight(rows: List[Dict[str, Any]], key: str = "weight") -> List[Dict[str, Any]]:
    def _w(row: Dict[str, Any]) -> float:
        try:
            return -float(row.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    return sorted(rows, key=lambda r: (_w(r), str(r.get("title") or r.get("name") or "")))


_EVAL_STATES: Tuple[StateID, ...] = ( StateID.SETTLEMENT, StateID.TEA_BREAK, StateID.LOBBY, StateID.BOSS_PREVIEW, StateID.ENV_SELECT,
    StateID.STRATEGY_SELECT, StateID.SPECIAL_MULTI_SELECT, StateID.SHOP_DECISION, StateID.SUPPLY, StateID.ENCOUNTER, StateID.PROTAGONIST_SELECT, StateID.COMBAT,
)
_MODAL_STATE_IDS = frozenset({ StateID.ENV_SELECT.value, StateID.STRATEGY_SELECT.value, StateID.PROTAGONIST_SELECT.value,
    StateID.SPECIAL_MULTI_SELECT.value, StateID.SUPPLY.value, StateID.ENCOUNTER.value,
    StateID.TEA_BREAK.value, StateID.BOSS_PREVIEW.value, StateID.SETTLEMENT.value, })


def _compute_frame_fingerprint(frame: Optional[np.ndarray], prev_thumb: Optional[np.ndarray],
                              prev_dhash: str) -> Tuple[Optional[np.ndarray], str, Dict[str, Any]]:
    """计算 64x36 灰度帧特征：亮度、帧间均差与 64-bit dHash（< 1ms）。"""
    unknown = {"frame_changed": True, "diff_mean": None, "brightness": None, "dhash": ""}
    if frame is None or getattr(frame, "size", 0) == 0:
        return prev_thumb, prev_dhash, unknown
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        thumb = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
        brightness = round(float(np.mean(thumb)), 1)
        small9 = cv2.resize(thumb, (9, 8), interpolation=cv2.INTER_AREA)
        val = 0
        for b in (small9[:, 1:] > small9[:, :-1]).flatten():
            val = (val << 1) | int(bool(b))
        dhash = f"{val:016x}"
        if prev_thumb is not None and prev_thumb.shape == thumb.shape:
            diff = np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))
            diff_mean = round(float(np.mean(diff)), 2)
            frame_changed = (diff_mean >= 1.5) or (dhash != prev_dhash)
        else:
            diff_mean, frame_changed = None, True
        return thumb, dhash, {"frame_changed": bool(frame_changed), "diff_mean": diff_mean, "brightness": brightness, "dhash": dhash}
    except Exception:
        return prev_thumb, prev_dhash, unknown


def _strip_snapshot_coords(snap: Dict[str, Any]) -> Dict[str, Any]:
    """剥离快照内所有语义槽位与按钮的冗余像素 box/center（不影响内部句柄表）。"""
    def _strip(item: Any) -> Any:
        return {k: v for k, v in item.items() if k not in ("box", "center")} if isinstance(item, dict) else item

    out = dict(snap)
    if isinstance(snap.get("board"), dict):
        board = snap["board"]
        out["board"] = {"front": [_strip(e) for e in (board.get("front") or ())], "back": [_strip(e) for e in (board.get("back") or ())]}
    for k in ("bench", "shop", "bag", "minerals"):
        if isinstance(snap.get(k), list):
            out[k] = [_strip(e) for e in snap[k]]
    if isinstance(snap.get("modal"), dict):
        modal = snap["modal"]
        out["modal"] = {**modal, "cards": [_strip(c) for c in (modal.get("cards") or ())]}
    if isinstance(snap.get("buttons"), dict):
        out["buttons"] = {bk: ([_strip(x) for x in bv] if isinstance(bv, list) else _strip(bv))
                          for bk, bv in snap["buttons"].items()}
    return out


def _is_extreme_brightness(diag: Optional[Dict[str, Any]]) -> bool:
    """Detect wave-transition black flashes (< 14) or boss-ult white overexposure (> 235)."""
    if not isinstance(diag, dict):
        return False
    raw = diag.get("brightness")
    if raw is None:
        return False
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return False
    return val < 14.0 or val > 235.0


def _apply_observe_projection(full_snap: Dict[str, Any], *, compact: bool = True, lite: bool = False,
                              fields: Optional[Sequence[str]] = None, unchanged: bool = False, diagnostics_info: Optional[Dict[str, Any]] = None,
                              include_diagnostics: bool = False, diagnostics_hint: Optional[str] = None) -> Dict[str, Any]:
    """统一出口格式化：处理 unchanged、diagnostics、lite 与点路径 fields 投影。"""
    base = _strip_snapshot_coords(full_snap) if compact else dict(full_snap)
    if unchanged:
        base["unchanged"] = True
    state_id = (base.get("state") or {}).get("id")
    if diagnostics_info is not None and (include_diagnostics or state_id == StateID.UNKNOWN.value):
        diag = dict(diagnostics_info)
        if diagnostics_hint:
            diag["hint"] = str(diagnostics_hint)
            diag["do_not_read_image"] = True
        elif base.get("unknown_fallback") is not None:
            diag["do_not_read_image"] = False
        base["diagnostics"] = diag
    if fields:
        return project_snapshot_dict(base, fields)
    if lite:
        projected = project_snapshot_dict(base, LITE_OBSERVE_FIELDS)
        hud_obj = projected.get("hud")
        if isinstance(hud_obj, dict):
            projected["hud"] = {k: v for k, v in hud_obj.items() if v is not None}
        projected["unchanged"] = True if unchanged else projected.get("unchanged", False)
        return projected
    return base


def _collect_ort_providers(rec: Optional[Any]) -> List[str]:
    """回读已加载 ONNX Runtime 会话真实生效的 providers（GPU 版缺 CUDA DLL 会静默回落 CPU）。"""
    providers: List[str] = []
    seen: set = set()

    def _add(sess: Optional[Any]) -> None:
        try:
            for p in (sess.get_providers() if sess is not None else ()):
                if p and p not in seen:
                    seen.add(p)
                    providers.append(p)
        except Exception:
            return

    if rec is None:
        return providers
    _add(getattr(getattr(rec, "arcface_classifier", None), "sess", None))
    yolo = getattr(rec, "yolo_model", None)
    _add(getattr(yolo, "session", None) or getattr(yolo, "sess", None))
    _add(getattr(getattr(rec, "metric_engine", None), "ort_session", None))
    return providers


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    except Exception:
        return None


def get_cli_temp_captures_dir() -> Path:
    """CLI / 插件标注截图专用临时目录（系统 TEMP，不污染仓库，关闭后端时自动清理）。"""
    d = Path(tempfile.gettempdir()) / "currency_wars_cli_captures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cleanup_cli_temp_captures() -> None:
    """清理 CLI / 插件临时标注截图目录。"""
    d = Path(tempfile.gettempdir()) / "currency_wars_cli_captures"
    if d.is_dir():
        shutil.rmtree(d, ignore_errors=True)


_ALLOWED_ANNOTATED_EXTS = frozenset({".jpg", ".jpeg", ".png"})


def resolve_cli_annotated_output_path(save_annotated: Any) -> Optional[Path]:
    """把 save_annotated 参数严格限制在临时标注目录内，防止任意路径文件覆写。"""
    if not save_annotated:
        return None
    temp_dir = get_cli_temp_captures_dir().resolve()
    raw_text = str(save_annotated).strip()
    if save_annotated is True or raw_text.lower() in ("true", "1", "temp", "auto"):
        return temp_dir / "live_annotated.jpg"
    # 仅保留安全文件名，丢弃任何目录组件与路径穿越片段
    normalized = raw_text.replace("\\", "/")
    base_name = Path(normalized).name
    if not base_name or base_name in (".", "..") or ".." in base_name:
        base_name = "live_annotated.jpg"
    stem = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in Path(base_name).stem).strip("._")
    ext = Path(base_name).suffix.lower()
    if ext not in _ALLOWED_ANNOTATED_EXTS:
        ext = ".jpg"
    safe_name = f"{stem or 'live_annotated'}{ext}"
    candidate = (temp_dir / safe_name).resolve()
    try:
        candidate.relative_to(temp_dir)
    except ValueError:
        return temp_dir / "live_annotated.jpg"
    return candidate


def _imwrite_unicode(path: Path, frame: np.ndarray) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(path.suffix.lower() or ".png", frame)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False

class CurrencyWarsBridge:
    """面向外部决策 Agent 的视觉感知 + 拟人操控统一运行时。"""

    def __init__(self, *, dry_run: bool = False, click_mode: ClickMode = ClickMode.PHYSICAL, require_foreground: bool = True, device: Optional[str] = None,
                 recognizer: Optional[Any] = None, executor: Optional[ActionExecutor] = None,
                 capturer: Optional[Any] = None, lazy_vision: bool = True, capture_mode: str = "on_demand",
                 capture_fps: float = 2.0, capture_min_interval_s: float = 0.35, target_matches: int = 0) -> None:
        self._lock = threading.RLock()
        # 无锁控制面健康快照：整字典原子替换（引用赋值天然原子），/health 不再与 YOLO/OCR 争抢 _lock
        self._control_state: Dict[str, Any] = { "busy": False, "current_action": None, "busy_since": None, "dry_run": bool(dry_run),
            "admin": False, "window": {"found": False, "foreground": False}, }
        self.dry_run = bool(dry_run)
        self.click_mode = click_mode
        self.require_foreground = bool(require_foreground)
        self.device = device
        self.capture_mode: str = "stream" if str(capture_mode or "").strip().lower() == "stream" else "on_demand"
        self.capture_fps: float = max(0.2, min(30.0, float(capture_fps or 2.0)))
        self.capture_min_interval_s: float = max(0.0, min(5.0, float(capture_min_interval_s)))
        self._last_live_grab_mono: float = 0.0
        self._recognizer: Optional[Any] = recognizer
        self._capturer: Optional[Any] = capturer
        self._executor: ActionExecutor = executor or ActionExecutor(
            dry_run=self.dry_run, default_mode=self.click_mode, require_foreground=self.require_foreground)
        self.ledger = BoardLedger()
        self.match_quota = MatchQuotaTracker(target_matches=target_matches)
        self._equip_catalog: Optional[EquipmentCatalog] = None
        self._equip_manager: Optional[Any] = None
        self._policy_engine_hint: Optional[Any] = None
        self._guides_cache: Optional[Tuple[str, int, List[Any]]] = None
        # equipment.json 原始条目缓存（mtime 失效）：equip 消耗品判定与 item 查询共用
        self._equip_meta_cache: Optional[Tuple[Any, Dict[str, Dict[str, Any]]]] = None
        self._frame_seq: int = 0
        self._last_ctx: Optional[PerceptionContext] = None
        self._last_snapshot: Optional[Dict[str, Any]] = None
        self._handle_targets: Dict[str, Dict[str, Any]] = {}
        self._last_observe_ts: float = 0.0
        self._last_observe_run_ocr: bool = True
        self._last_frame_thumb: Optional[np.ndarray] = None
        self._last_frame_dhash: str = ""
        self._last_diagnostics: Optional[Dict[str, Any]] = None
        # 自动战斗 / 战斗切屏画面波动检测状态机（均为标量，零分配）
        self._last_combat_ts: float = 0.0
        self._last_combat_dhash: str = ""
        self._wrote_ephemeral_capture: bool = False
        if not lazy_vision:
            self._ensure_recognizer()

    # ------------------------------------------------------------------ 懒加载组件
    def _ensure_recognizer(self) -> Any:
        with self._lock:
            if self._recognizer is None:
                from core.perception.recognizer import LiveGameRecognizer

                self._recognizer = LiveGameRecognizer(device=self.device, enable_metric=True, enable_ocr=True, warmup=True, save_session=False)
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
        """懒加载内置装备引擎，供 equip 复用「随便骰子零装备铁律」等同源规则守卫。"""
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

    # ------------------------------------------------------------------ 无锁控制面快照
    def control_state(self) -> Dict[str, Any]:
        snap = getattr(self, "_control_state", None)
        if not isinstance(snap, dict):
            return {"busy": False, "current_action": None, "busy_since": None, "dry_run": bool(self.dry_run), "admin": False,
                    "window": {"found": False, "foreground": False}}
        return dict(snap)

    def _publish_control_state(self, **fields: Any) -> None:
        cur = self.control_state()
        cur.update(fields)
        self._control_state = cur

    def mark_busy(self, action: str, *, dry_run: Optional[bool] = None) -> None:
        fields: Dict[str, Any] = {"busy": True, "current_action": str(action or ""), "busy_since": time.time()}
        if dry_run is not None:
            fields["dry_run"] = bool(dry_run)
        self._publish_control_state(**fields)

    def mark_idle(self) -> None:
        self._publish_control_state(busy=False, current_action=None, busy_since=None)

    def health_lite(self) -> Dict[str, Any]:
        """lite 探活的无锁快照（契约字段不变，附带熔断锁存态）。"""
        snap = self.control_state()
        window = snap.get("window") if isinstance(snap.get("window"), dict) else {}
        return { "ok": True, "admin": bool(snap.get("admin", False)),
            "dry_run": bool(snap.get("dry_run", self.dry_run)), "fused": bool(getattr(self._executor, "is_fused", False)),
            "window": {"found": bool(window.get("found", False)), "foreground": bool(window.get("foreground", False))},
            "busy": bool(snap.get("busy", False)), "current_action": snap.get("current_action"), "busy_since": snap.get("busy_since"),
        }

    def configure(self, *, dry_run: Optional[bool] = None, require_foreground: Optional[bool] = None,
                  click_mode: Optional[str] = None, capture_mode: Optional[str] = None, capture_fps: Optional[float] = None,
                  capture_min_interval_s: Optional[float] = None, target_matches: Optional[int] = None) -> Dict[str, Any]:
        """动态修改运行中后端的安全/操控配置（D6 单调 dry_run：只允许收紧，严禁放宽）。"""
        with self._lock:
            if dry_run is not None:
                want = bool(dry_run)
                if (not want) and bool(self.dry_run):
                    logger.warning("拒绝 config 放宽 dry_run：当前为演练模式(True)，禁止 True -> False")
                    return {"ok": False, "reason": "monotonic_dry_run_violation", "dry_run": True, "error": ("当前后端以 dry_run=True 演练模式运行，禁止通过 configure 放宽为实机注入；"
                                      "如确需实机操控，请使用 cw daemon restart 以实机参数重启后端")}
                self.dry_run = want
                self._executor.dry_run = self.dry_run
                self._publish_control_state(dry_run=self.dry_run)
            if require_foreground is not None:
                want_fg = bool(require_foreground)
                if (not want_fg) and bool(self.require_foreground) and (not bool(self.dry_run)):
                    logger.warning("拒绝非 dry_run 模式下放宽 require_foreground：禁止 True -> False")
                    return {"ok": False, "reason": "monotonic_foreground_violation", "require_foreground": True,
                            "error": ("实机操控模式下禁止通过 configure 关闭前台窗口守护（require_foreground=True -> False）；"
                                      "请先切换为 dry_run=True 或保持前台安全闭环")}
                self.require_foreground = want_fg
                self._executor.require_foreground = self.require_foreground
            if click_mode is not None:
                mode_norm = str(click_mode).strip().lower()
                valid = {m.value for m in ClickMode}
                if mode_norm == "background_msg" or mode_norm not in valid:
                    # 后台 PostMessage 直发会绕过前台焦点安全闭环，必须显式拒绝而非静默降级
                    logger.warning("拒绝切换到不支持的 click_mode: %s", mode_norm)
                    return {"ok": False, "reason": "unsupported_click_mode", "click_mode": self.click_mode.value,
                            "error": ("不支持 click_mode=background_msg：后台 PostMessage 直发会绕过前台焦点安全闭环，"
                                      "请使用 physical 或 fast_restore")}
                for m in ClickMode:
                    if m.value == mode_norm:
                        self.click_mode = m
                        self._executor.default_mode = m
                        break
            if capture_mode is not None:
                cm = str(capture_mode).strip().lower()
                if cm in ("on_demand", "stream"):
                    self.capture_mode = cm
                    if (cm == "on_demand" and self._capturer is not None
                            and getattr(self._capturer, "is_running", False)):
                        try:
                            self._capturer.stop()
                        except Exception:
                            pass
            if capture_fps is not None:
                fps_val = _coerce_seconds(capture_fps, 2.0, 0.2, 30.0)
                if fps_val is None:
                    return {"ok": False, "reason": "invalid_params", "error": f"Invalid capture_fps: {capture_fps!r}"}
                self.capture_fps = fps_val
                if self._capturer is not None and hasattr(self._capturer, "set_max_fps_override"):
                    self._capturer.set_max_fps_override(self.capture_fps)
            if capture_min_interval_s is not None:
                interval_val = _coerce_seconds(capture_min_interval_s, 0.35, 0.0, 5.0)
                if interval_val is None:
                    return {"ok": False, "reason": "invalid_params", "error": f"Invalid capture_min_interval_s: {capture_min_interval_s!r}"}
                self.capture_min_interval_s = interval_val
            if target_matches is not None:
                if isinstance(target_matches, bool) or not isinstance(target_matches, (int, float)) or not math.isfinite(float(target_matches)):
                    return {"ok": False, "reason": "invalid_params", "error": f"Invalid target_matches: {target_matches!r}"}
                tm_int = int(target_matches)
                if tm_int < 0 or tm_int > 999:
                    return {"ok": False, "reason": "invalid_params", "error": f"target_matches must be in [0, 999], got {tm_int}"}
                self.match_quota.set_target(tm_int)
            return self.status()

    def status(self, *, lite: bool = False) -> Dict[str, Any]:
        with self._lock:
            cap, hwnd, win_title, capture_running = self._capturer, None, "", False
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
            try:
                is_fg = bool(self._executor.is_game_foreground(hwnd=hwnd)) if hwnd else False
            except Exception:
                is_fg = False
            admin = bool(is_admin())
            # 刷新无锁控制面快照：/health 后续可直接读它而不抢锁
            self._publish_control_state(admin=admin, dry_run=self.dry_run, window={"found": bool(hwnd), "foreground": bool(is_fg)})
            fused = bool(getattr(self._executor, "is_fused", False))
            if lite:
                return {"ok": True, "admin": admin, "dry_run": self.dry_run, "fused": fused, "window": {"found": bool(hwnd), "foreground": is_fg}, "match_quota": self.match_quota.snapshot()}
            rec = self._recognizer
            uipi = check_uipi_compatibility(hwnd=hwnd)
            last_diag = getattr(self._executor, "last_input_diag", None)
            return { "ok": True, "admin": admin,
                "integrity_level": (uipi.get("self") or {}).get("label"), "ui_access": (uipi.get("self") or {}).get("ui_access"),
                "target_integrity_level": (uipi.get("target") or {}).get("label") if uipi.get("target") else None,
                "uipi_ok": uipi.get("uipi_ok"), "uipi_reason": str(uipi.get("reason") or ""), "dpi_awareness": dpi_awareness_state(),
                "last_input_diag": dict(last_diag) if isinstance(last_diag, dict) and last_diag else None, "dry_run": self.dry_run, "fused": fused,
                "fused_reason": str(getattr(self._executor, "fused_reason", "") or ""),
                "click_mode": self.click_mode.value, "require_foreground": self.require_foreground,
                "window": {"found": bool(hwnd), "hwnd": int(hwnd) if hwnd else None, "title": str(win_title or ""), "foreground": is_fg},
                "capture_running": capture_running, "capture_mode": self.capture_mode,
                "capture_fps": self.capture_fps, "capture_min_interval_s": self.capture_min_interval_s, "vision_loaded": rec is not None,
                "vision_device": str(getattr(rec, "device", "")) if rec is not None else "",
                "arcface_loaded": bool(getattr(rec, "arcface_classifier", None) is not None) if rec is not None else False,
                "ort_providers": _collect_ort_providers(rec), "frame_seq": self._frame_seq,
                "last_observe_age_s": round(time.time() - self._last_observe_ts, 2) if self._last_observe_ts > 0 else None,
                "last_state": (self._last_snapshot or {}).get("state", {}).get("id") if self._last_snapshot else None,
                "ledger_round": int(getattr(self.ledger, "round_num", 1) or 1),
                "match_quota": self.match_quota.snapshot(), }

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
            if self._wrote_ephemeral_capture:
                self._wrote_ephemeral_capture = False
                cleanup_cli_temp_captures()

    # ------------------------------------------------------------------ 视觉观测
    def _grab_live_frame(self, timeout_s: float = 2.0) -> Tuple[Optional[np.ndarray], str]:
        """低频按需抓帧：默认 on_demand 单帧（空闲 0% 截屏开销），流模式上限 2 FPS。"""
        cap = self._ensure_capturer()
        if self.capture_min_interval_s > 0.0 and self._last_live_grab_mono > 0.0:
            gap = self._last_live_grab_mono + self.capture_min_interval_s - time.monotonic()
            while gap > 0.0:
                time.sleep(min(gap, self.capture_min_interval_s))
                gap = self._last_live_grab_mono + self.capture_min_interval_s - time.monotonic()

        def _single() -> Optional[np.ndarray]:
            if not hasattr(cap, "capture_single_frame"):
                return None
            try:
                return cap.capture_single_frame(timeout=max(0.5, float(timeout_s)))
            except TypeError:
                return cap.capture_single_frame()

        def _ok(frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
            return frame if frame is not None and getattr(frame, "size", 0) > 0 else None

        if self.capture_mode == "on_demand":
            single = _ok(_single())
            if single is not None:
                self._last_live_grab_mono = time.monotonic()
                return single, "live:on_demand"
            if getattr(cap, "is_running", False) and hasattr(cap, "get_latest_frame"):
                frame = _ok(cap.get_latest_frame(timeout=0.25))
                if frame is not None:
                    self._last_live_grab_mono = time.monotonic()
                    return frame, "live:stream"
            return None, "live:window_not_found"

        if hasattr(cap, "set_max_fps_override"):
            cap.set_max_fps_override(self.capture_fps)
        if not getattr(cap, "is_running", False) and not cap.start():
            single = _ok(_single())
            if single is not None:
                self._last_live_grab_mono = time.monotonic()
                return single, "live:single"
            return None, "live:window_not_found"
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        while time.monotonic() < deadline:
            frame = _ok(cap.get_latest_frame(timeout=0.25))
            if frame is not None:
                self._last_live_grab_mono = time.monotonic()
                return frame, "live:low_fps_stream"
            time.sleep(0.05)
        single = _ok(_single())
        if single is not None:
            self._last_live_grab_mono = time.monotonic()
            return single, "live:single"
        return None, "live:no_frame"

    def observe(self, *, image_path: Optional[str] = None, run_ocr: bool = True,
                save_annotated: Optional[str] = None, with_hints: bool = False, compact: bool = True,
                lite: bool = False, fields: Optional[Sequence[str]] = None, diagnostics: bool = False, frame_override: Optional[np.ndarray] = None,
                report_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """采集当前画面（或指定离线图片），运行视觉感知管线并返回结构化观测 JSON。

        Token 优化：默认 compact=True（省略冗余 box/center）、lite/fields 投影、实时帧未变去重
        （灰度均差 < 1.5 且 dHash 相同免重跑 YOLO/OCR，返回 unchanged=True）、unknown 自动诊断。
        """
        with self._lock:
            t0 = time.perf_counter()
            source, frame = "live", frame_override
            if frame is None and image_path:
                img_p, path_err = _resolve_safe_bridge_path(image_path)
                if path_err or img_p is None:
                    return {"ok": False, "reason": "path_outside_project",
                            "error": f"image_path outside allowed project or temp directory: {image_path}"}
                frame = _imread_unicode(img_p)
                if frame is None:
                    return {"ok": False, "error": f"无法读取图片文件: {img_p}"}
                source = f"image:{img_p}"
            elif frame is None and report_override is None:
                frame, source = self._grab_live_frame()
                if frame is None:
                    return {"ok": False, "source": source, "error": ("未捕获到《崩坏：星穹铁道》游戏画面（请确认游戏已启动且窗口未最小化，"
                                      "或传入 --image 进行离线测试）")}
            t_cap_ms = (time.perf_counter() - t0) * 1000.0
            thumb, dhash, diag_info = _compute_frame_fingerprint( frame, self._last_frame_thumb, self._last_frame_dhash)
            can_dedup = ( report_override is None and not save_annotated and frame is not None
                and self._last_snapshot is not None and not diag_info.get("frame_changed", True)
                and bool(run_ocr) == self._last_observe_run_ocr
                and (not with_hints or "hints" in self._last_snapshot)
                and (time.time() - self._last_observe_ts) <= 15.0
            )
            if can_dedup:
                self._last_diagnostics = diag_info
                return _apply_observe_projection( self._last_snapshot, compact=bool(compact), lite=bool(lite), fields=fields,
                    unchanged=True, diagnostics_info=diag_info, include_diagnostics=bool(diagnostics),
                    diagnostics_hint=self._combat_diagnostics_hint(self._last_snapshot))
            t1 = time.perf_counter()
            if report_override is not None:
                report = dict(report_override)
            else:
                rec = self._ensure_recognizer()
                if save_annotated:
                    # save_annotated 与正常 observe 必须同一份 OCR 语义；旧实现无 run_ocr 形参时优雅降级
                    kwargs: Dict[str, Any] = {"save_session": False, "write_preview_file": False, "render_annotations": True, "run_ocr": bool(run_ocr)}
                    try:
                        report = rec.process_and_identify(frame, **kwargs)
                    except TypeError:
                        kwargs.pop("run_ocr", None)
                        report = rec.process_and_identify(frame, **kwargs)
                else:
                    report = rec.recognize(frame, run_ocr=bool(run_ocr), run_metric=True)
            t_vis_ms = (time.perf_counter() - t1) * 1000.0
            ctx = PerceptionContext.from_recognizer_report(frame, report)
            self.ledger.sync_from_perception(ctx)
            annotated_saved: Optional[str] = None
            if save_annotated:
                ann_frame = report.get("annotated_frame")
                if ann_frame is None:
                    ann_frame = frame
                if ann_frame is not None:
                    out_p = resolve_cli_annotated_output_path(save_annotated)
                    if out_p is not None and _imwrite_unicode(out_p, ann_frame):
                        annotated_saved = str(out_p)
                        try:
                            out_p.resolve().relative_to(get_cli_temp_captures_dir().resolve())
                            self._wrote_ephemeral_capture = True
                        except Exception:
                            pass
            snapshot = self._build_snapshot( ctx=ctx, report=report, source=source,
                latency_ms={"capture": round(t_cap_ms, 1), "vision": round(t_vis_ms, 1), "total": round((time.perf_counter() - t0) * 1000.0, 1)},
                annotated_image=annotated_saved, with_hints=with_hints, run_ocr=bool(run_ocr))
            self._frame_seq += 1
            snapshot.frame_id = self._frame_seq
            self._last_ctx = ctx
            self._last_observe_ts = time.time()
            self._last_observe_run_ocr = bool(run_ocr)
            if frame is not None and report_override is None:
                self._last_frame_thumb, self._last_frame_dhash = thumb, dhash
            self._last_diagnostics = diag_info
            full_snap = snapshot.to_dict()
            full_snap["ok"] = True
            self._last_snapshot = full_snap
            return _apply_observe_projection( full_snap, compact=bool(compact), lite=bool(lite), fields=fields, unchanged=False,
                diagnostics_info=diag_info, include_diagnostics=bool(diagnostics), diagnostics_hint=self._combat_diagnostics_hint(full_snap))

    @staticmethod
    def _combat_diagnostics_hint(snap: Optional[Dict[str, Any]]) -> Optional[str]:
        """自动战斗/切屏波动期禁止读图的诊断提示（其它情况返回 None，不浪费 Token）。"""
        hud = (snap or {}).get("hud") or {}
        if bool(hud.get("screen_fluctuating", False)):
            return ("当前处于自动战斗或切屏画面波动期（screen_fluctuating=true），禁止读图："
                    "请直接调用 wait_until(until='ready') 等待画面稳定")
        if bool(hud.get("auto_combat", False)):
            return ("当前处于自动战斗/战斗态（auto_combat=true），禁止读图："
                    "请直接调用 wait_until(until='combat_end') 等待战斗结束")
        return None

    # ------------------------------------------------------------------ 快照构建
    def _build_snapshot(self, *, ctx: PerceptionContext, report: Dict[str, Any], source: str, latency_ms: Dict[str, float], annotated_image: Optional[str],
                        with_hints: bool, run_ocr: bool = True) -> ObservationSnapshot:
        sw, sh = get_ctx_resolution(ctx)
        dets = list(getattr(ctx, "detections", ()) or ())
        extra = dict(getattr(ctx, "extra_info", None) or {})
        season_mgr = get_season_manager()
        alias_map = get_data_repository().get_json("character_alias.json", default={}) or {}

        def pretty(raw_n: Any) -> str:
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

        # 2. HUD 字段汇总（run_ocr=False 时禁止回落未初始化台账默认值 0，避免静默误报 gold=0）
        if run_ocr:
            stage_code = str(extra.get("stage_code") or extra.get("stage") or extra.get("_cached_stage_code") or "").strip()
            if not stage_code:
                for d in dets:
                    if d.get("class_name") == "num_stage":
                        stage_code = extract_stage_code(extract_detection_ocr_text(d, ctx)) or stage_code
                        if stage_code:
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
            hp_val, gold_val = extra.get("hp"), ctx.gold
            cur_pop, max_pop = ctx.current_pop, ctx.max_pop
            tp_power, modal_title = None, str(extra.get("modal_title_text") or "").strip()

        battle_dets = [d for d in dets if d.get("class_name") == "btn_battle"]
        in_action = any(is_btn_battle_in_action(b, ctx) for b in battle_dets)
        confirm_det = find_confirm_button_by_ocr(ctx) or find_modal_confirm_button(ctx)
        has_buy_exp = any(d.get("class_name") == "btn_buy_exp" for d in dets)
        has_shop_cards = any(d.get("class_name") == "slot_shop" for d in dets)
        has_live_board = bool(battle_dets) and any(d.get("class_name") == "slot_front" for d in dets)
        # 弹窗态：状态机命中弹窗类且存在弹窗特征（标题/确认按钮/无实战棋盘），
        # 避免「仅收起商店的常规备战棋盘」被误标为弹窗。
        is_modal_state = (top_state_id in _MODAL_STATE_IDS) and ( bool(modal_title) or (confirm_det is not None) or not has_live_board)
        # 弹窗态下 YOLO 也会把选项卡标为 slot_shop，只有确有买经验控件时才算商店展开
        shop_open = (not is_modal_state and (has_shop_cards or has_buy_exp)) or (is_modal_state and has_buy_exp)

        # ---- 自动战斗 / 战斗切屏波动识别（文本优先：绝不让 Agent 在特效帧读图）----
        auto_battle_dets = [d for d in dets if d.get("class_name") == "btn_auto_battle"]
        auto_battle_visible = bool(auto_battle_dets)
        is_combat_state = top_state_id == StateID.COMBAT.value
        auto_combat = bool(in_action or auto_battle_visible or is_combat_state)
        stable_ui = (bool(modal_title) or (confirm_det is not None) or bool(battle_dets)
                     or bool(has_buy_exp) or bool(has_shop_cards))
        now_ts = time.time()
        if auto_combat:
            self._last_combat_ts = now_ts
        recent_combat = bool(self._last_combat_ts > 0.0 and (now_ts - self._last_combat_ts) <= 4.0)
        cur_dhash = str((self._last_diagnostics or {}).get("dhash") or "")
        # 波动判定：最近 4s 内打过仗，本帧既非战斗态、又 unknown 或没有任何稳定控件 = 切屏/特效转场帧。
        # 刻意不把「dHash 每帧都变」单独作为条件，否则战后正常棋盘会被判波动，令 wait_until 空转。
        screen_fluctuating = bool(recent_combat and (not auto_combat)
                                  and (top_state_id == StateID.UNKNOWN.value or not stable_ui))
        if (auto_combat or recent_combat) and cur_dhash:
            self._last_combat_dhash = cur_dhash
        hud: Dict[str, Any] = { "stage": stage_code or None, "gold": int(gold_val) if gold_val is not None else None,
            "hp": int(hp_val) if hp_val is not None else None, "current_pop": int(cur_pop) if cur_pop is not None else None,
            "max_pop": int(max_pop) if max_pop is not None else None, "trailblaze_power": int(tp_power) if tp_power is not None else None,
            "modal_title": modal_title or None, "in_action": bool(in_action),
            "shop_open": bool(shop_open), "is_modal": bool(is_modal_state), "shop_surface": None,
            "auto_battle_visible": bool(auto_battle_visible), "auto_combat": bool(auto_combat),
            "screen_fluctuating": bool(screen_fluctuating), "ocr": bool(run_ocr), }
        if auto_combat or screen_fluctuating:
            hud["do_not_read_image"] = True
            hud["recommended_action"] = ("wait_until(until='ready')" if screen_fluctuating
                                         else "wait_until(until='combat_end')")

        # 3. 句柄表：场上前/后排、备战席、商店卡牌、背包、晶矿与全部按钮
        handles: Dict[str, Dict[str, Any]] = {}

        def slot_entry(handle: str, s: Any, name: str, *, bench: bool = False) -> Dict[str, Any]:
            box, center = normalize_box_center({"box": s.box, "center": s.center})
            occ = bool(s.is_occupied and name and name != "empty")
            entry: Dict[str, Any] = { "handle": handle, "slot_id": int(s.slot_id), "name": name if occ else "",
                "star": int(s.star or 1) if occ else 0, "occupied": occ, "items": list(s.equipped_items or []), "box": box, "center": center,
            }
            if bench:
                entry["clickable_box"] = bool(occ and is_clickable_special_item(name))
            return entry

        def collect(slots: List[Any], prefix: str, *, bench: bool = False) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for idx, s in enumerate(slots):
                h = f"{prefix}:{idx}"
                entry = slot_entry(h, s, pretty(s.role_name), bench=bench)
                out.append(entry)
                handles[h] = entry
            return out

        front_list = collect(sorted([s for s in self.ledger.field_slots if getattr(s, "row", "前排") == "前排"], key=lambda s: (s.center[0], s.slot_id)), "front")
        back_list = collect(sorted([s for s in self.ledger.field_slots if getattr(s, "row", "") == "后排"], key=lambda s: (s.center[0], s.slot_id)), "back")
        bench_list = collect(sorted(list(self.ledger.bench_slots), key=lambda s: (s.center[0], s.slot_id)), "bench", bench=True)

        raw_shop = [d for d in dets if d.get("class_name") == "slot_shop"]
        raw_shop.sort(key=lambda d: (normalize_box_center(d)[1][0], normalize_box_center(d)[1][1]))
        if raw_shop and getattr(ctx, "frame", None) is not None:
            if any(not resolve_card_option_text(c, ctx) for c in raw_shop):
                # extract_slots_ocr_if_needed 仅接受两个位置参数（旧实现误传关键字导致补齐永久失败）
                try:
                    extract_slots_ocr_if_needed(raw_shop, ctx)
                except Exception as exc:
                    logger.warning("卡面 OCR 按需补齐失败（已降级为无 OCR 文本）: %s", exc)
        shop_list: List[Dict[str, Any]] = []
        modal_cards: List[Dict[str, Any]] = []
        for idx, c in enumerate(raw_shop):
            box, center = normalize_box_center(c)
            name = str(c.get("name") or "")
            is_empty = bool(c.get("is_empty", False)) or name.lower() in ("", "empty")
            sim = float(c.get("similarity") or (c.get("match") or {}).get("similarity") or 0.0)
            ocr_txt = resolve_card_option_text(c, ctx)
            cost_val = c.get("cost")
            if cost_val is None and not is_empty and season_mgr:
                ch_cfg = season_mgr.get_character(name)
                cost_val = getattr(ch_cfg, "cost", None) if ch_cfg is not None else None
            if not is_modal_state or has_buy_exp:
                shop_entry = {"handle": f"shop:{idx}", "index": idx, "name": "" if is_empty else name,
                              "cost": int(cost_val) if cost_val is not None else None, "empty": is_empty,
                              "sim": round(sim, 4), "ocr": ocr_txt[:SHOP_OCR_MAX_CHARS] if ocr_txt else "", "box": box, "center": center}
                shop_list.append(shop_entry)
                handles[f"shop:{idx}"] = shop_entry
            card_entry = {"handle": f"card:{idx}", "index": idx, "name": "" if is_empty else name,
                          "ocr": ocr_txt[:CARD_OCR_MAX_CHARS] if ocr_txt else "", "sim": round(sim, 4), "box": box, "center": center}
            # 正常备战商店态不再把 5 张卡重复塞入 modal.cards（防误判弹窗并省 Token），
            # 但句柄表始终保留 card:i 以兼容未判别弹窗时的 pick_card 兜底。
            if is_modal_state or not shop_open:
                modal_cards.append(card_entry)
            handles[f"card:{idx}"] = card_entry

        if raw_shop or any(d.get("class_name") == "slot_special_shop" for d in dets):
            try:
                surface = classify_shop_surface(ctx, extra=extra, shop_cards=raw_shop, board_ledger=self.ledger)
            except Exception as exc:
                logger.debug("shop_surface 同源判定失败（已降级为 None）: %s", exc)
                surface = None
            hud["shop_surface"] = surface if surface in (SHOP_SURFACE_TRAIN, SHOP_SURFACE_REGULAR) else None

        right_x = int(sw * GLOBAL_SETTINGS.equipment.right_zone_x_ratio)
        raw_bag = [d for d in dets if d.get("class_name") == "slot_item"
                   and normalize_box_center(d)[1][0] >= right_x]
        raw_bag.sort(key=lambda d: (normalize_box_center(d)[1][1], normalize_box_center(d)[1][0]))
        bag_list: List[Dict[str, Any]] = []
        for it in raw_bag:
            box, center = normalize_box_center(it)
            iname = str(it.get("name") or "")
            if bool(it.get("is_empty", False)) or iname.lower() in ("", "empty"):
                continue
            entry = {"handle": f"bag:{len(bag_list)}", "index": len(bag_list), "name": iname,
                     "kind": get_item_kind(iname), "sim": round(float(it.get("similarity") or 0.0), 4), "box": box, "center": center}
            bag_list.append(entry)
            handles[entry["handle"]] = entry

        raw_minerals = sorted([d for d in dets if d.get("class_name") == "drop_mineral"], key=lambda d: normalize_box_center(d)[1][0])
        minerals_list: List[Dict[str, Any]] = []
        for idx, m in enumerate(raw_minerals):
            box, center = normalize_box_center(m)
            entry = {"handle": f"mineral:{idx}", "index": idx, "box": box, "center": center}
            minerals_list.append(entry)
            handles[entry["handle"]] = entry

        def btn_dict(det: Optional[Dict[str, Any]], handle_name: str) -> Optional[Dict[str, Any]]:
            if det is None:
                return None
            box, center = normalize_box_center(det)
            obj = {"handle": handle_name, "ocr": str(extract_detection_ocr_text(det, ctx) or "").strip(), "box": box, "center": center}
            handles[handle_name] = obj
            return obj

        # battle_primary 严格排除确认按钮：唯一按钮是「点击空白处继续/确认」时不得重复赋给两个句柄
        battle_candidates = [b for b in battle_dets if not (confirm_det is not None and b is confirm_det)]
        battle_primary = (max(battle_candidates, key=lambda d: normalize_box_center(d)[1][0])
                          if battle_candidates else None)
        refresh_dets = sorted([d for d in dets if d.get("class_name") == "btn_refresh"], key=lambda d: normalize_box_center(d)[1][0])
        refresh_entries = [rd for rd in (btn_dict(det, f"refresh:{i}") for i, det in enumerate(refresh_dets)) if rd]
        buy_exp_det = next((d for d in dets if d.get("class_name") == "btn_buy_exp"), None)
        gold_det = next((d for d in dets if d.get("class_name") == "num_gold"), None)
        auto_det = auto_battle_dets[0] if auto_battle_dets else None
        sp_shop_det = next((d for d in dets if d.get("class_name") == "slot_special_shop"), None)

        # 其余可点击按钮统一收纳进 buttons[extra]（句柄 btn:extra:k），避免只能靠原始坐标盲点
        claimed = {id(det) for det in (battle_primary, confirm_det, buy_exp_det, gold_det, auto_det, sp_shop_det)
                   if isinstance(det, dict)}
        claimed.update(id(det) for det in refresh_dets)
        extra_buttons: List[Dict[str, Any]] = []
        for det in dets:
            cls_name = str(det.get("class_name") or "")
            if not cls_name.startswith("btn_") or id(det) in claimed:
                continue
            x_box, x_center = normalize_box_center(det)
            entry = {"handle": f"btn:extra:{len(extra_buttons)}", "class_name": cls_name, "ocr": str(extract_detection_ocr_text(det, ctx) or "").strip(),
                     "box": x_box, "center": x_center}
            extra_buttons.append(entry)
            handles[entry["handle"]] = entry

        buttons = { "battle": btn_dict(battle_primary, "btn:battle"), "confirm": btn_dict(confirm_det, "btn:confirm"),
            "refresh": refresh_entries[0] if refresh_entries else None, "refresh_all": refresh_entries,
            "buy_exp": btn_dict(buy_exp_det, "btn:buy_exp"), "gold": btn_dict(gold_det, "btn:gold"), "auto_battle": btn_dict(auto_det, "btn:auto_battle"),
            "special_shop": btn_dict(sp_shop_det, "btn:special_shop"), "extra": extra_buttons, }

        # 弹窗单列刷新句柄配对：按最近水平中心 x 绑定 refresh:j，让 Agent 精确刷新某一格
        for card in (modal_cards if refresh_entries else ()):
            try:
                card_cx = float((card.get("center") or [0, 0])[0])
            except (TypeError, ValueError, IndexError):
                continue
            best_idx = min(range(len(refresh_entries)), key=lambda i: abs(float((refresh_entries[i].get("center") or [0, 0])[0]) - card_cx))
            card["refresh_handle"] = f"refresh:{best_idx}"

        modal: Dict[str, Any] = {"title": modal_title or None, "card_count": len(modal_cards), "cards": modal_cards, "has_confirm": confirm_det is not None}
        dialog_info = self._extract_confirm_dialog_info(ctx, sw=int(sw), sh=int(sh), confirm_det=confirm_det, modal_cards=modal_cards, run_ocr=run_ocr)
        if dialog_info:
            modal.update(dialog_info)

        unknown_fallback: Optional[Dict[str, Any]] = None
        if top_state_id == StateID.UNKNOWN.value and (not auto_combat) and (not screen_fluctuating):
            frame_ref = getattr(ctx, "frame", None)
            ocr_elements = self._collect_full_frame_ocr_elements(ctx, frame_ref) if run_ocr else []
            if ocr_elements and not getattr(ctx, "ocr_tokens", None):
                try:
                    ctx.ocr_tokens = [dict(el) for el in ocr_elements]
                    ctx.all_ocr_text = " ".join(str(el.get("text") or "") for el in ocr_elements if el.get("text"))
                    rescored: List[Tuple[StateID, float]] = []
                    for sid in _EVAL_STATES:
                        try:
                            res2 = MultiModalScorer.evaluate_state(sid, ctx)
                            sc2 = float(res2) if res2 is not None else 0.0
                        except Exception:
                            sc2 = 0.0
                        if sc2 > 0.0:
                            rescored.append((sid, round(sc2, 4)))
                    rescored.sort(key=lambda pair: pair[1], reverse=True)
                    if rescored and rescored[0][0] != StateID.UNKNOWN:
                        state_scores = rescored
                        top_state_id, top_state_score = rescored[0][0].value, rescored[0][1]
                        if top_state_id in _MODAL_STATE_IDS:
                            hud["is_modal"] = True
                except Exception:
                    pass
            if top_state_id == StateID.UNKNOWN.value:
                fb_image: Optional[str] = annotated_image
                if fb_image is None and frame_ref is not None and getattr(frame_ref, "size", 0) > 0:
                    fb_path = resolve_cli_annotated_output_path("unknown_fallback.jpg")
                    if fb_path is not None and _imwrite_unicode(fb_path, frame_ref):
                        fb_image = str(fb_path)
                        self._wrote_ephemeral_capture = True
                unknown_fallback = {
                    "reason": "unrecognized_stable_screen",
                    "image_path": fb_image,
                    "ocr_elements": ocr_elements[:60],
                    "ocr_count": len(ocr_elements),
                    "guidance": (
                        "Unrecognized stable non-combat screen. "
                        "Multimodal agents: inspect image_path; "
                        "text-only agents: locate buttons/text via ocr_elements (text + center) and act with click(x, y)."
                    ),
                }

        # 主角光环固定位：最上方 y 最小的 slot_front（与 protagonist_node.py 同源），单独注册句柄
        if top_state_id == StateID.PROTAGONIST_SELECT.value:
            proto_dets = [d for d in dets if d.get("class_name") == "slot_front"]
            if proto_dets:
                proto_det = min(proto_dets, key=lambda d: (normalize_box_center(d)[1][1], normalize_box_center(d)[1][0]))
                proto_box, proto_center = normalize_box_center(proto_det)
                proto_match = (min(front_list, key=lambda e: ((float(e["center"][0]) - float(proto_center[0])) ** 2
                                                             + (float(e["center"][1]) - float(proto_center[1])) ** 2))
                               if front_list else None)
                if proto_match is not None:
                    proto_slot: Dict[str, Any] = dict(proto_match)
                else:
                    p_name = pretty(extract_slot_role_name(proto_det))
                    proto_slot = {"slot_id": -1, "name": p_name, "star": int(proto_det.get("star") or 1),
                                  "occupied": bool(not proto_det.get("is_empty", False) and p_name), "items": [], "box": proto_box, "center": proto_center}
                proto_slot["handle"] = "protagonist:0"
                proto_slot["front_handle"] = (proto_match or {}).get("handle")
                proto_slot["fixed_protagonist"] = True
                handles["protagonist:0"] = proto_slot
                modal["protagonist_slot"] = { "handle": "protagonist:0", "front_handle": proto_slot.get("front_handle"),
                    "name": str(proto_slot.get("name") or ""), "occupied": bool(proto_slot.get("occupied")), "star": int(proto_slot.get("star") or 0),
                    "center": list(proto_slot.get("center") or proto_center), "box": list(proto_slot.get("box") or proto_box),
                    "rule": "最上方 y 最小的 slot_front 为固定主角位（与 protagonist_node.py 同源）", }

        if top_state_id == StateID.BOSS_PREVIEW.value or any(is_boss_preview_card(d, sw, sh) for d in dets):
            modal["boss_preview"] = self._extract_boss_preview_block(ctx)

        hud["match_quota"] = self.match_quota.observe(ctx, state_id=top_state_id)
        hints = (self._build_read_only_hints(front_list, back_list, bench_list, shop_list, hud, ctx=ctx,
                                             ledger=self.ledger, bag_list=bag_list) if with_hints else None)
        self._handle_targets = handles
        return ObservationSnapshot( timestamp=time.time(), source=source, resolution=[int(sw), int(sh)],
            state={"id": top_state_id, "score": top_state_score, "candidates": [{"id": sid.value, "score": sc} for sid, sc in state_scores[:4]]},
            hud=hud, board={"front": front_list, "back": back_list}, bench=bench_list, shop=shop_list,
            bag=bag_list, minerals=minerals_list, buttons=buttons, modal=modal,
            ocr_summary=str(getattr(ctx, "all_ocr_text", "") or "").strip()[:OCR_SUMMARY_MAX_CHARS],
            latency_ms=latency_ms, annotated_image=annotated_image, hints=hints, unknown_fallback=unknown_fallback)

    def _collect_full_frame_ocr_elements(self, ctx: PerceptionContext, frame: Optional[np.ndarray]) -> List[Dict[str, Any]]:
        """Collect structured full-screen OCR elements [{text, center, box, score}] for text-only agent fallback."""
        tokens: List[Dict[str, Any]] = []
        raw_existing = getattr(ctx, "ocr_tokens", None) or ()
        if frame is not None and getattr(frame, "size", 0) > 0 and self._recognizer is not None:
            ocr_eng = getattr(self._recognizer, "ocr_engine", None)
            fn = getattr(ocr_eng, "recognize_full_frame", None) if ocr_eng is not None else None
            if callable(fn):
                try:
                    full_toks = fn(frame, max_width=1280, use_cache=True) or ()
                    if full_toks:
                        raw_existing = full_toks
                except Exception as exc:
                    logger.debug("full-frame OCR fallback error: %s", exc)
        for tok in raw_existing:
            if not isinstance(tok, dict):
                continue
            txt = str(tok.get("text") or "").strip()
            if not txt:
                continue
            box, center = normalize_box_center(tok)
            if center == [0, 0] and box == [0, 0, 0, 0]:
                continue
            tokens.append({
                "text": txt,
                "center": [int(center[0]), int(center[1])],
                "box": [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
                "score": round(float(tok.get("score") or tok.get("conf") or 0.0), 3),
            })
        tokens.sort(key=lambda item: (item["box"][1] // 24, item["box"][0]))
        return tokens

    def _extract_confirm_dialog_info(
        self, ctx: PerceptionContext, *, sw: int, sh: int, confirm_det: Optional[Dict[str, Any]],
        modal_cards: Sequence[Dict[str, Any]], run_ocr: bool = True,
    ) -> Dict[str, Any]:
        """Extract centered confirmation dialog body text and flag high-risk prompts (e.g. halo overwrite)."""
        if confirm_det is None or len(modal_cards) > 0 or not run_ocr:
            return {}
        x_lo, x_hi = sw * 0.16, sw * 0.84
        y_lo, y_hi = sh * 0.20, sh * 0.80
        raw_tokens = list(getattr(ctx, "ocr_tokens", None) or ())
        center_texts: List[Tuple[int, int, str]] = []

        def _collect(tok_list: Sequence[Any]) -> None:
            for t in tok_list:
                if not isinstance(t, dict):
                    continue
                txt = str(t.get("text") or "").strip()
                if not txt:
                    continue
                _b, c = normalize_box_center(t)
                cx, cy = float(c[0]), float(c[1])
                if x_lo <= cx <= x_hi and y_lo <= cy <= y_hi:
                    center_texts.append((int(cy) // 24, int(cx), txt))

        _collect(raw_tokens)
        frame = getattr(ctx, "frame", None)
        if not center_texts and frame is not None and getattr(frame, "size", 0) > 0:
            _collect(self._collect_full_frame_ocr_elements(ctx, frame))
        if not center_texts:
            return {}
        center_texts.sort(key=lambda item: (item[0], item[1]))
        dedup_parts: List[str] = []
        for _ry, _rx, txt in center_texts:
            if not dedup_parts or dedup_parts[-1] != txt:
                dedup_parts.append(txt)
        body = " | ".join(dedup_parts)[:480]
        if not body:
            return {}
        danger_kws = list((get_data_repository().get_ui_keywords("special_multi_select") or {}).get("confirm_dialog_danger_keywords") or ())
        matched_danger = [kw for kw in danger_kws if kw and kw in body]
        out: Dict[str, Any] = {
            "text": body,
            "is_confirm_dialog": True,
        }
        if matched_danger:
            out["danger_warning"] = f"high_risk_confirm_dialog({','.join(matched_danger[:3])})"
        return out

    def _extract_boss_preview_block(self, ctx: PerceptionContext) -> Dict[str, Any]:
        """首领预览结构化块：首领名 / 敌方词缀 / 奇遇伙伴 / 首领克制对策（复用状态机同源解析）。"""
        bosses: List[str] = []
        affixes: List[str] = []
        try:
            from core.state_machine.nodes.boss_preview_node import ( extract_enemy_affixes_from_ctx, extract_match_bosses_from_ctx,
            )

            bosses = [str(b).strip() for b in (extract_match_bosses_from_ctx(ctx) or []) if b]
            affixes = [str(a).strip() for a in (extract_enemy_affixes_from_ctx(ctx) or []) if a]
        except Exception as exc:
            logger.warning("首领预览同源解析失败（已降级为空列表）: %s", exc)

        partner = ""
        for det in (getattr(ctx, "detections", ()) or ()):
            if det.get("class_name") == "slot_partner":
                partner = str(extract_detection_ocr_text(det, ctx) or "").strip()
                if partner:
                    break

        counters: List[Dict[str, Any]] = []
        if bosses:
            try:
                from core.decision.boss_counter import resolve_boss_counter_profile
            except Exception:
                resolve_boss_counter_profile = None  # type: ignore[assignment]
            if resolve_boss_counter_profile is not None:
                for bname in bosses:
                    try:
                        prof = resolve_boss_counter_profile(bname)
                    except Exception:
                        prof = None
                    if prof is None or not bool(getattr(prof, "active", False)):
                        continue
                    counters.append({ "boss": prof.boss_name, "group_name": prof.group_name, "severity": prof.severity,
                        "summary": prof.summary, "counter_bonds": list(prof.counter_bonds),
                        "counter_roles": list(prof.counter_roles), "avoid_bonds": list(prof.avoid_bonds),
                        "avoid_roles": list(prof.avoid_roles), "need_healer": bool(prof.need_healer), "need_cleanse": bool(prof.need_cleanse),
                    })
        return {"bosses": bosses, "affixes": affixes, "partner": partner or None, "boss_counters": counters}

    def _build_read_only_hints(self, front_list: List[Dict[str, Any]], back_list: List[Dict[str, Any]],
                               bench_list: List[Dict[str, Any]], shop_list: List[Dict[str, Any]],
                               hud: Dict[str, Any], *, ctx: Optional[PerceptionContext] = None, ledger: Optional[Any] = None,
                               bag_list: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """纯只读参考信息：羁绊计数、角色定位与可选 ML 参考分（绝不替 Agent 做决定）。"""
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

                bag_names = [b["name"] for b in (bag_list or ()) if b.get("name")] if bag_list else None
                score_kwargs = build_live_score_kwargs(pe, ctx=ctx, ledger=ledger if ledger is not None else self.ledger,
                                                       hud=hud, board_roles=board_names, bench_roles=bench_names, items=bag_names)
                shop_scores = {k: round(float(v), 2) for k, v in pe.lineup_model_scorer.score_candidates(
                    board_roles=board_names, bench_roles=bench_names, candidate_roles=shop_names, **score_kwargs).items()}
            except Exception:
                shop_scores = {}
        interest_info: Optional[Dict[str, int]] = None
        gold_val = hud.get("gold")
        if isinstance(gold_val, int) and gold_val >= 0:
            tier = min(50, (gold_val // 10) * 10)
            interest_info = {"tier": tier, "gold_above_tier": gold_val - tier, "next_tier_gap": (tier + 10 - gold_val) if tier < 50 else 0}
        owned_total: Dict[str, int] = {}
        owned_1star: Dict[str, int] = {}
        for slot in front_list + back_list + bench_list:
            nm = str(slot.get("name") or "").strip() if slot.get("occupied") else ""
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
            shop_info.append({"handle": c.get("handle"), "name": nm, "cost": c.get("cost"), "bonds": list(pe.get_character_bonds(nm) or ()),
                              "position": str(getattr(pos_mode, "value", pos_mode or "DUAL_ROLE")) if ch_cfg else "", "owned_copies": owned_total.get(nm, 0),
                              "upgrades_on_buy": owned_1star.get(nm, 0) >= 2})
        craftable: List[Dict[str, Any]] = []
        if bag_list:
            cat = self._ensure_equip_catalog()
            basics = [cat.resolve_equipment_name(str(b.get("name") or "")) or str(b.get("name") or "")
                      for b in bag_list if b.get("name")]
            basics = [bn for bn in basics if cat.is_basic_item(bn)]
            seen_pairs: set = set()
            for i in range(len(basics)):
                for j in range(i + 1, len(basics)):
                    a, b = sorted((basics[i], basics[j]))
                    if (a, b) in seen_pairs:
                        continue
                    prod = cat.synthesis_recipes.get((a, b)) or cat.synthesis_recipes.get((b, a))
                    if prod:
                        seen_pairs.add((a, b))
                        craftable.append({"components": [a, b], "product": prod, "weight": round(float(cat.get_equipment_weight(prod)), 2)})
            craftable.sort(key=lambda x: x["weight"], reverse=True)
        out_hints: Dict[str, Any] = { "active_bond_counts": dict(sorted(bond_counts.items(), key=lambda kv: kv[1], reverse=True)),
            "missing_role_types": missing_roles, "ml_shop_bonus_reference": shop_scores,
            "interest": interest_info, "shop_info": shop_info, "craftable_recipes": craftable[:10], }
        if bool(hud.get("shop_open", False)):
            out_hints["shop_occlusion_warning"] = "shop_open may cover edge minerals; close shop to verify remaining drops"
        return out_hints

    # ------------------------------------------------------------------ 动作执行层
    def _resolve_target(self, handle_or_pos: Any) -> Optional[Dict[str, Any]]:
        if isinstance(handle_or_pos, str):
            key = handle_or_pos.strip().lower()
            if key in self._handle_targets:
                return self._handle_targets[key]
            if key in ("front", "back"):  # 容错简写：自动挑选该行首个空槽
                prefix = f"{key}:"
                cands = [v for k, v in self._handle_targets.items()
                         if k.startswith(prefix) and not v.get("occupied", False)]
                if cands:
                    return cands[0]
                same_row = [v for k, v in self._handle_targets.items() if k.startswith(prefix)]
                return same_row[0] if same_row else None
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

    def _geom(self) -> Tuple[int, int, Optional[PerceptionContext]]:
        cap_w, cap_h = self._resolution()
        return cap_w, cap_h, self._last_ctx

    def _with_dry_run(self, dry_run: Optional[bool]) -> bool:
        """单次请求的演练开关：严格单调只降不升（后端以 dry_run 启动时请求体无法反向放开）。"""
        return True if self.dry_run else bool(dry_run)

    def _recompute_in_action(self) -> bool:
        """基于最近一次感知上下文实时重算 in_action（无 _last_ctx 时回退快照 hud）。"""
        ctx = self._last_ctx
        if ctx is not None:
            battle_dets = [d for d in (getattr(ctx, "detections", ()) or ()) if d.get("class_name") == "btn_battle"]
            if battle_dets:
                return any(is_btn_battle_in_action(b, ctx) for b in battle_dets)
        return bool(((self._last_snapshot or {}).get("hud") or {}).get("in_action", False))

    def _has_live_frame_source(self) -> bool:
        return bool(self._capturer is not None or "_grab_live_frame" in self.__dict__
                    or type(self)._grab_live_frame is not CurrencyWarsBridge._grab_live_frame)

    def _grab_post_drag_frame(self) -> Optional[np.ndarray]:
        if ("_grab_live_frame" in self.__dict__
                or type(self)._grab_live_frame is not CurrencyWarsBridge._grab_live_frame):
            try:
                res = self._grab_live_frame(timeout_s=0.35)
            except TypeError:
                res = self._grab_live_frame()
            frame = res[0] if isinstance(res, tuple) else res
            return frame if (frame is not None and getattr(frame, "size", 0) > 0) else None
        cap = self._capturer
        if cap is None:
            return None

        def _latest() -> Optional[np.ndarray]:
            if not hasattr(cap, "get_latest_frame"):
                return None
            try:
                return cap.get_latest_frame(timeout=0.2)
            except TypeError:
                return cap.get_latest_frame()

        def _valid(frame: Optional[np.ndarray]) -> bool:
            return frame is not None and getattr(frame, "size", 0) > 0

        frame = _latest() if getattr(cap, "is_running", False) else None
        if not _valid(frame) and hasattr(cap, "capture_single_frame"):
            frame = cap.capture_single_frame()
        if not _valid(frame):
            frame = _latest()
        return frame if _valid(frame) else None

    def _extract_post_bag_from_dets(self, dets: Sequence[Dict[str, Any]], *, refresh_handles: bool = True) -> List[Dict[str, Any]]:
        """Extract ordered right-side bag items from post-drag detections and refresh bag:* handles."""
        sw, _sh = self._resolution()
        right_x = int(max(1, sw) * GLOBAL_SETTINGS.equipment.right_zone_x_ratio)
        raw_bag = [
            d for d in dets
            if isinstance(d, dict) and d.get("class_name") == "slot_item"
            and normalize_box_center(d)[1][0] >= right_x
            and not bool(d.get("is_empty", False))
            and str(d.get("name") or "").strip().lower() not in ("", "empty", "none", "null", "空")
        ]
        raw_bag.sort(key=lambda d: (normalize_box_center(d)[1][1], normalize_box_center(d)[1][0]))
        compact_bag: List[Dict[str, Any]] = []
        if refresh_handles:
            for k in list(self._handle_targets.keys()):
                if k.startswith("bag:"):
                    self._handle_targets.pop(k, None)
        for idx, it in enumerate(raw_bag):
            box, center = normalize_box_center(it)
            iname = str(it.get("name") or "").strip()
            h = f"bag:{idx}"
            compact_bag.append({"handle": h, "index": idx, "name": iname, "kind": get_item_kind(iname)})
            if refresh_handles:
                self._handle_targets[h] = {
                    "handle": h, "index": idx, "name": iname, "kind": get_item_kind(iname),
                    "sim": round(float(it.get("similarity") or 0.0), 4), "box": box, "center": center,
                }
        return compact_bag

    def _verify_drag_drop(self, act_kind: str, src: Dict[str, Any], dst: Optional[Dict[str, Any]],
                          pre_ctx: Optional[PerceptionContext], *, settle_s: float = 0.16, result_out: Optional[Dict[str, Any]] = None) -> bool:
        """实机模式下两段式轻量回读局部槽位状态，确认拖拽确实落地并回传最新 post_bag。"""
        def _mark_skip(reason: str) -> None:
            if isinstance(result_out, dict):
                result_out["verification"] = reason

        if not self._has_live_frame_source():
            return True

        def _single_pass(wait_s: float) -> Optional[bool]:
            if wait_s > 0.0:
                time.sleep(min(0.6, float(wait_s)))
            post_frame = self._grab_post_drag_frame()
            if post_frame is None:
                _mark_skip("skipped_empty_frame")
                return True
            rec = self._recognizer
            if rec is not None:
                try:
                    if hasattr(rec, "recognize"):
                        post_report = rec.recognize(post_frame, run_ocr=False, run_metric=True)
                    else:
                        post_report = rec.process_and_identify(post_frame, save_session=False, write_preview_file=False, render_annotations=False)
                    dets = list((post_report or {}).get("detections") or ())
                except Exception:
                    dets = []
                if not dets:
                    _mark_skip("skipped_empty_frame")
                if dets:
                    if act_kind in ("equip", "sell") and isinstance(result_out, dict):
                        result_out["post_bag"] = self._extract_post_bag_from_dets(dets, refresh_handles=True)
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
                        best_d, best_dist = None, float(max_dist) * float(max_dist)
                        for d in dets:
                            if d.get("class_name") not in classes:
                                continue
                            c = normalize_box_center(d)[1]
                            dx, dy = float(c[0]) - tx, float(c[1]) - ty
                            d2 = dx * dx + dy * dy
                            if d2 <= best_dist:
                                best_dist, best_d = d2, d
                        return best_d

                    def _det_empty(d: Dict[str, Any]) -> bool:
                        return bool(d.get("is_empty", False)) or str(d.get("name") or "").strip().lower() in ( "", "empty", "none", "null", "空")

                    src_name = _norm_role(src.get("name"))
                    src_occ = bool(src.get("occupied", bool(src_name)))
                    dst_name = _norm_role(dst.get("name")) if dst else ""
                    dst_occ = bool(dst.get("occupied", bool(dst_name))) if dst else False

                    def _moved(src_det: Optional[Dict[str, Any]], dst_det: Optional[Dict[str, Any]]) -> bool:
                        """通用判定：源槽位变空/换名，或目标槽位出现该角色。"""
                        src_changed = False
                        if src_det is not None:
                            src_changed = _det_empty(src_det) or ( bool(src_name) and _norm_role(src_det.get("name")) != src_name)
                        dst_changed = False
                        if dst_det is not None:
                            post_dst_empty = _det_empty(dst_det)
                            post_dst_name = _norm_role(dst_det.get("name"))
                            dst_changed = (post_dst_empty != (not dst_occ)) or (dst_occ and post_dst_name != dst_name) or (
                                (not dst_occ) and (not post_dst_empty) and post_dst_name == src_name and bool(src_name))
                        return bool(src_changed or dst_changed)

                    if act_kind == "deploy":
                        src_det = _find_nearest(src.get("center"), ("slot_bench",))
                        dst_det = _find_nearest(dst.get("center") if dst else None, ("slot_front",))
                        if src_det is not None or dst_det is not None:
                            if src_det is None and any(d.get("class_name") == "slot_bench" for d in dets):
                                src_det = {"is_empty": True, "name": ""}
                            return _moved(src_det, dst_det)
                    elif act_kind in ("swap", "retract"):
                        classes = ("slot_front", "slot_bench")
                        if act_kind == "swap" and src_occ and dst_occ and src_name and src_name == dst_name:
                            return verify_local_slot_roi_changed(getattr(pre_ctx, "frame", None), post_frame, src, dst)
                        src_det = _find_nearest(src.get("center"), classes)
                        dst_det = _find_nearest(dst.get("center") if dst else None, classes)
                        if src_det is not None or dst_det is not None:
                            return _moved(src_det, dst_det)
                    elif act_kind == "sell":
                        pre_bag_total = len((self._last_snapshot or {}).get("bag") or ())
                        post_bag_list = (result_out.get("post_bag") if isinstance(result_out, dict) else None) or []
                        src_det = _find_nearest(src.get("center"), ("slot_bench", "slot_front"))
                        if src_det is not None:
                            if _det_empty(src_det) or (bool(src_name) and _norm_role(src_det.get("name")) != src_name):
                                return True
                            if len(post_bag_list) > pre_bag_total:
                                return True
                            return False
                        if any(d.get("class_name") in ("slot_bench", "slot_front") for d in dets):
                            return True
                    elif act_kind == "equip":
                        item_name = str(src.get("name") or "").strip()
                        sw, _sh = self._resolution()
                        right_x = int(max(1, sw) * GLOBAL_SETTINGS.equipment.right_zone_x_ratio)
                        pre_bag_all = list((self._last_snapshot or {}).get("bag") or ())
                        pre_cnt = sum(1 for b in pre_bag_all if str(b.get("name") or "").strip() == item_name)
                        post_bag = [d for d in dets if d.get("class_name") == "slot_item"
                                    and normalize_box_center(d)[1][0] >= right_x and not _det_empty(d)]
                        src_det = _find_nearest(src.get("center"), ("slot_item",))
                        if src_det is not None or post_bag or pre_cnt > 0:
                            post_same = sum(1 for d in post_bag if str(d.get("name") or "").strip() == item_name)
                            src_changed = (src_det is None) or _det_empty(src_det) or (str(src_det.get("name") or "").strip() != item_name)
                            bag_shrank = len(pre_bag_all) > 0 and len(post_bag) < len(pre_bag_all)
                            return bool(src_changed or (pre_cnt > 0 and post_same < pre_cnt) or bag_shrank)
            return verify_local_slot_roi_changed(getattr(pre_ctx, "frame", None), post_frame, src, None if act_kind == "sell" else dst)

        if _single_pass(settle_s):
            return True
        # Two-stage retry: game equip-synthesis / unit-sell animations often take 220-380ms to settle.
        return bool(_single_pass(0.22))

    def _check_foreground_for_live_input(self, act: str, eff_dry: bool) -> Optional[ActionResponse]:
        """实机键鼠下发前统一校验游戏窗口与前台焦点（绝不允许以 background_msg 绕过）。"""
        if eff_dry or not self.require_foreground:
            return None
        hwnd = self._executor.get_game_hwnd()
        if not hwnd:
            return self._r(act, False, "未找到《崩坏：星穹铁道》游戏窗口，已安全拦截操作", eff_dry, skipped=True, reason="window_not_found")
        if not self._executor.is_game_foreground(hwnd=hwnd):
            return self._r(act, False, "游戏窗口未处于前台焦点，已安全拦截操作（请先调用 focus）", eff_dry, skipped=True, reason="window_not_foreground")
        return None

    def _sleep_releasing_lock(self, seconds: float) -> None:
        """轮询间隔内临时释放实例锁，保证 /status 与 /config 不被长等待饿死。"""
        secs = float(seconds)
        if secs <= 0.0:
            return
        released = False
        try:
            self._lock.release()
            released = True
        except RuntimeError:
            released = False
        try:
            time.sleep(secs)
        finally:
            if released:
                self._lock.acquire()

    def _normalize_skip_reason(self, reason: Any) -> str:
        r = str(reason or "").strip()
        return "window_not_foreground" if r == "foreground_mismatch" else r

    def _r(self, act: str, ok: bool, message: str, d: bool, *, reason: str = "", skipped: bool = False,
           detail: Optional[Dict[str, Any]] = None, observation: Optional[Dict[str, Any]] = None,
           results: Optional[List[Dict[str, Any]]] = None, completed: Optional[int] = None, total: Optional[int] = None) -> ActionResponse:
        """统一回执构造：全部 28 个动作共用同一响应形状。"""
        return ActionResponse(ok=ok, action=act, message=message, dry_run=d, reason=reason, skipped=skipped, detail=dict(detail or {}), observation=observation,
                              results=results, completed=completed, total=total)

    def _drag_between(self, p: Dict[str, Any], src: Dict[str, Any], dst: Dict[str, Any], verify_kind: str,
                      ctx: Optional[PerceptionContext], cap_w: int, cap_h: int) -> Tuple[bool, str, Dict[str, Any]]:
        """拟人拖拽 + 落地回读，返回 (ok, reason, meta)。"""
        meta: Dict[str, Any] = {}
        readback = float(p.get("readback_delay_s", 0.16))
        ok = drag_safe( self._executor, tuple(src["center"]), tuple(dst["center"]), cap_w, cap_h,
            verify_fn=lambda: self._verify_drag_drop(verify_kind, src, dst, ctx, settle_s=readback, result_out=meta), result_out=meta)
        return ok, ("" if ok else self._normalize_skip_reason(meta.get("reason") or "drag_failed")), meta

    def execute(self, action: str, params: Optional[Dict[str, Any]] = None, *, dry_run: Optional[bool] = None,
                observe_after: bool = False, observe_delay_s: float = 0.25, observe_with_hints: bool = False, observe_compact: bool = True,
                observe_fields: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """执行 Agent 下发的单条或批量语义化操作。"""
        act = str(action or "").strip().lower().replace("-", "_")
        p = dict(params or {})
        eff_dry = self._with_dry_run(dry_run)
        with self._lock:
            self.mark_busy(act, dry_run=eff_dry)
            try:
                self._executor.dry_run = eff_dry
                exec_start_ts = time.time()
                hist_obj = getattr(self._executor, "action_history", None)
                hist_tail_before = hist_obj[-1] if (hist_obj is not None and len(hist_obj) > 0) else None
                try:
                    resp = self._dispatch_action_locked(act, p, eff_dry)
                except EmergencyAbortException as exc:
                    resp = self._r(act, False, f"触发物理应急熔断 (Shift+ESC/左上角): {exc}", eff_dry, reason="emergency_abort")
                except Exception as exc:
                    resp = self._r(act, False, f"动作执行异常: {exc}", eff_dry, reason="exception")
                finally:
                    self._executor.dry_run = bool(self.dry_run)
                self._attach_input_diagnostics(resp, eff_dry, exec_start_ts, hist_obj, hist_tail_before)
                if observe_after and resp.ok and act not in ("reset_match", "wait_until"):
                    if eff_dry:
                        resp.detail.setdefault("observe_after_skipped", "dry_run")
                    else:
                        delay_val = _coerce_seconds(observe_delay_s, 0.25, 0.0, 2.0)
                        if delay_val is None:
                            delay_val = 0.25
                        if delay_val > 0.0:
                            time.sleep(delay_val)
                        resp.observation = self.observe(with_hints=bool(observe_with_hints), compact=bool(observe_compact), fields=observe_fields)
                # 回执中的 dry_run 必须是真实生效值（单调只降不升后的结果）
                resp.dry_run = bool(eff_dry)
                return resp.to_dict()
            finally:
                self.mark_idle()

    def _attach_input_diagnostics(self, resp: ActionResponse, eff_dry: bool, exec_start_ts: float, hist_obj: Any, hist_tail_before: Any) -> None:
        """把底层 ActionExecutor 的精确拦截原因（UIPI / SendInput 拦截 / 光标未移动）透传到回执。"""
        if resp.ok or eff_dry:
            return
        rec_after = hist_obj[-1] if (hist_obj is not None and len(hist_obj) > 0) else None
        new_rec = rec_after if (rec_after is not None and rec_after is not hist_tail_before) else None
        diag_obj: Optional[Dict[str, Any]] = None
        raw_reason = ""
        if isinstance(new_rec, dict) and new_rec.get("skipped"):
            raw_reason = str(new_rec.get("reason") or "")
            if isinstance(new_rec.get("input_diag"), dict):
                diag_obj = dict(new_rec["input_diag"])
        if diag_obj is None:
            cand = getattr(self._executor, "last_input_diag", None)
            if (isinstance(cand, dict) and cand.get("ok") is False
                    and float(cand.get("ts") or 0.0) >= (exec_start_ts - 0.1)):
                diag_obj = dict(cand)
                if not raw_reason:
                    raw_reason = str(cand.get("reason") or "")
        norm_r = self._normalize_skip_reason(raw_reason)
        if norm_r and resp.reason in ("", "click_failed", "drag_failed"):
            resp.reason = norm_r
        if diag_obj is not None:
            resp.detail.setdefault("input_diag", diag_obj)
        if resp.reason in ("uipi_access_denied", "send_input_blocked", "input_blocked_cursor_unmoved"):
            resp.skipped = True
            if resp.reason not in resp.message:
                resp.message = f"{resp.message}（底层输入被拦截: {resp.reason}）"

    # ------------------------------------------------------------------ 动作分发表
    #: 语义动作 -> 处理器方法名（28 个动作全覆盖，新增动作只需加一行）
    HANDLERS: Dict[str, str] = { "buy": "_act_buy", "refresh": "_act_refresh", "buy_exp": "_act_buy_exp",
        "toggle_shop": "_act_toggle_shop", "battle": "_act_battle", "confirm": "_act_confirm",
        "pick_card": "_act_pick_card", "deploy": "_act_deploy", "swap": "_act_swap", "sell": "_act_sell",
        "retract": "_act_retract", "set_protagonist": "_act_set_protagonist", "equip": "_act_equip",
        "click_item": "_act_click_item", "pickup_mineral": "_act_pickup_mineral", "pickup_all_minerals": "_act_pickup_all_minerals",
        "open_train_shop": "_act_open_train_shop", "safe_exit": "_act_safe_exit", "click": "_act_click",
        "drag": "_act_drag", "hover": "_act_hover", "scroll": "_act_scroll", "key": "_act_key",
        "wait": "_act_wait", "wait_until": "_act_wait_until", "focus": "_act_focus",
        "reset_match": "_act_reset_match", "reset_abort": "_act_reset_abort", "batch": "_act_batch", }
    #: 需要已建立句柄表（先 observe）的动作
    _HANDLE_ACTIONS = frozenset({ "buy", "refresh", "buy_exp", "toggle_shop", "battle", "confirm", "pick_card", "deploy", "swap",
        "sell", "equip", "click_item", "pickup_mineral", "pickup_all_minerals", "open_train_shop", "retract", "set_protagonist", })

    def _dispatch_action_locked(self, act: str, p: Dict[str, Any], eff_dry: bool, *, depth: int = 0) -> ActionResponse:
        handler_name = self.HANDLERS.get(act)
        if handler_name is None:
            return self._r(act, False, f"未知动作类型: {act}", eff_dry, reason="unknown_action")
        if act in self._HANDLE_ACTIONS and not self._handle_targets and self._frame_seq == 0:
            return self._r(act, False, f"尚未执行 observe（句柄表为空），无法执行 {act}；请先调用 observe 构建语义句柄表",
                           eff_dry, reason="not_observed")
        handler: Callable[..., ActionResponse] = getattr(self, handler_name)
        return handler(p, eff_dry, depth) if act == "batch" else handler(p, eff_dry)

    # ------------------------------------------------------------------ 动作处理器
    def _act_reset_match(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        self.ledger.reset_for_new_match()
        GLOBAL_MATCH_STATE.reset_for_new_match()
        if self._recognizer is not None:
            try:
                from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

                SlotMetricMatcher.reset_temporal_tracker(self._recognizer)
            except Exception:
                pass
        self._handle_targets.clear()
        self._last_frame_thumb, self._last_frame_dhash, self._last_diagnostics = None, "", None
        return self._r("reset_match", True, "已清空台账、时序锁与对局运行态", d)

    def _reset_native_abort_latch(self) -> Dict[str, Any]:
        """把解除熔断转发给原生数据面（NativeDataPlaneClient.reset_abort）。

        原生管道未开启/不可用时返回 {"requested": False}，绝不因此让本地解除失败；
        原生侧仍报告 fused=True 时如实回传（说明熔断没有真正解除）。
        """
        out: Dict[str, Any] = {"requested": False}
        try:
            from core.infra._native_hook import get_native_client, native_enabled
        except Exception:
            return out
        if not native_enabled():
            return out
        try:
            client = get_native_client()
            if client is None:
                return out
            out["requested"] = True
            res = client.reset_abort()
            if isinstance(res, dict):
                out.update({"ok": not bool(res.get("fused", False)), "fused": bool(res.get("fused", False)), "result": res})
            else:
                out.update({"ok": True, "fused": False})
        except Exception as exc:  # 原生通道故障绝不影响本地解除
            logger.warning("原生数据面 reset_abort 转发失败（本地熔断已解除）: %s", exc)
            out.update({"ok": False, "error": str(exc)})
        return out

    def _act_reset_abort(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        # 物理急停熔断的唯一显式解除入口：必须 confirm=True 防误触发
        if not bool(p.get("confirm", False)):
            return self._r("reset_abort", False, "reset_abort 需要显式 confirm=True 才可解除熔断锁存态", d, reason="confirm_required")
        self._executor.reset_abort()
        native = {"requested": False}
        # 演练模式只解除本地标志，绝不向真实原生数据面下发状态变更
        if not d:
            native = self._reset_native_abort_latch()
        detail: Dict[str, Any] = {"fused": False, "native_reset": bool(native.get("requested", False))}
        if native.get("requested"):
            detail["native"] = native
        if bool(native.get("fused", False)):
            return self._r("reset_abort", False, "本地熔断已解除，但原生数据面仍处于 FUSED 锁存态（fused=true）", d,
                           reason="native_fused", detail={**detail, "fused": True})
        return self._r("reset_abort", True, "已解除物理急停熔断锁存态（fused=False），键鼠输入恢复", d, detail=detail)

    def _act_wait(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        raw_secs = p.get("seconds", p.get("sec", 0.3))
        secs = _coerce_seconds(raw_secs, 0.3, 0.05, 60.0)
        if secs is None:
            return self._r("wait", False, f"Invalid wait seconds: {raw_secs!r}", d,
                           reason="invalid_params", detail={"invalid_param": "seconds", "raw": repr(raw_secs)})
        if bool(getattr(self._executor, "is_fused", False)):
            return self._r("wait", False, "检测到物理急停熔断锁存，拒绝等待（请先显式 reset_abort）", d,
                           reason="emergency_abort", detail={"seconds": round(secs, 2), "waited_s": 0.0})
        if not d:
            # 按 0.25s 小步长分段休眠，每步检测熔断锁存，保证物理急停可及时中断长等待
            remaining = secs
            while remaining > 0.0:
                if bool(getattr(self._executor, "is_fused", False)):
                    waited = round(secs - remaining, 2)
                    return self._r("wait", False, f"检测到物理急停熔断锁存，已中断等待（已等待 {waited:.2f}s）", d,
                                   reason="emergency_abort", detail={"seconds": round(secs, 2), "waited_s": waited})
                step = min(0.25, remaining)
                time.sleep(step)
                remaining -= step
        return self._r("wait", True, f"等待 {secs:.2f}s", d, detail={"seconds": secs})

    def _act_wait_until(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "wait_until"
        until = str(p.get("until") or "ready").strip().lower()
        raw_timeout = p.get("timeout_s", p.get("timeout", 45.0))
        timeout_s = _coerce_seconds(raw_timeout, 45.0, 0.5, 600.0)
        if timeout_s is None:
            return self._r(act, False, "wait_until 的 timeout_s 非法（必须是 0.5~600 的有限数字，null 视为默认 45s）", d,
                           reason="invalid_params", detail={"until": until, "invalid_param": "timeout_s", "raw": repr(raw_timeout),
                                                           "expected": "number in [0.5, 600]"})
        raw_poll = p.get("poll_interval_s", p.get("interval_s", 2.5))
        poll_s = _coerce_seconds(raw_poll, 2.5, 0.1, 10.0)
        if poll_s is None:
            return self._r(act, False, "wait_until 的 poll_interval_s 非法（必须是 0.1~10 的有限数字，null 视为默认 2.5s）", d,
                           reason="invalid_params", detail={"until": until, "invalid_param": "poll_interval_s", "raw": repr(raw_poll),
                                                           "expected": "number in [0.1, 10]"})
        raw_cf = p.get("confirm_frames")
        confirm_frames = _coerce_int(raw_cf, 2, lo=1, hi=5)
        if confirm_frames is None:
            return self._r(act, False, f"Invalid wait_until confirm_frames: {raw_cf!r}", d,
                           reason="invalid_params", detail={"until": until, "invalid_param": "confirm_frames", "raw": repr(raw_cf)})
        want_compact, want_hints = bool(p.get("compact", True)), bool(p.get("with_hints", False))
        want_lite, want_fields = bool(p.get("lite", False)), p.get("fields")
        if bool(getattr(self._executor, "is_fused", False)):
            return self._r(act, False, "检测到物理急停熔断锁存，拒绝 wait_until（请先显式 reset_abort）", d, reason="emergency_abort",
                           detail={"until": until, "timeout_s": timeout_s, "polls": 0, "fused": True})
        if d:
            return self._r(act, True, f"演练模式：模拟本地等待条件 until={until} (timeout={timeout_s:.1f}s)", d,
                           detail={"until": until, "timeout_s": timeout_s, "poll_interval_s": poll_s, "confirm_frames": confirm_frames, "matched": True, "polls": 0})
        initial_state = str(((self._last_snapshot or {}).get("state") or {}).get("id") or "")
        t_start = time.monotonic()
        deadline = t_start + timeout_s
        polls = 0
        match_streak = 0
        last_matched_sid = ""
        last_snap: Optional[Dict[str, Any]] = None

        def _is_matched(snap: Dict[str, Any]) -> bool:
            if not snap or not snap.get("ok"):
                return False
            # Reject black wave-transition flashes and boss-ult white overexposure flashes.
            diag_now = snap.get("diagnostics") or self._last_diagnostics
            if _is_extreme_brightness(diag_now):
                return False
            sid = str((snap.get("state") or {}).get("id") or "")
            hud_d = snap.get("hud") or {}
            # 战斗态三源合一：in_action / auto_battle_visible / auto_combat，另加 state id 兜底，
            # 避免单帧读不到按钮文字就误判战斗结束而提前退出。
            in_combat = bool(hud_d.get("in_action", False) or hud_d.get("auto_battle_visible", False)
                             or hud_d.get("auto_combat", False) or sid == StateID.COMBAT.value)
            is_mod = bool(hud_d.get("is_modal", False))
            fluctuating = bool(hud_d.get("screen_fluctuating", False))
            if until in ("in_action_false", "combat_end"):
                return is_mod or (not in_combat)
            if until == "modal":
                return is_mod
            if until == "state_change":
                return bool(sid) and sid != initial_state
            # default ready: 弹窗出现，或（非战斗、非画面波动、且状态明确）才算就绪
            return is_mod or ((not in_combat) and (not fluctuating) and sid not in ("", StateID.UNKNOWN.value))

        while True:
            if bool(getattr(self._executor, "is_fused", False)):
                return self._r(act, False, "检测到物理急停熔断锁存，已立即中止 wait_until", d, reason="emergency_abort",
                               detail={"until": until, "polls": polls, "fused": True, "elapsed_s": round(time.monotonic() - t_start, 2)})
            polls += 1
            raw_snap = self.observe(compact=want_compact, with_hints=False, lite=False)
            last_snap = raw_snap
            if not raw_snap.get("ok"):
                return self._r(act, False, f"wait_until 观测失败: {raw_snap.get('error', '')}", d, reason="observe_failed",
                               detail={"until": until, "polls": polls, "elapsed_s": round(time.monotonic() - t_start, 2)},
                               observation=raw_snap)
            mq_snap = (raw_snap.get("hud") or {}).get("match_quota") or {}
            if bool(mq_snap.get("quota_reached", False)):
                elapsed = round(time.monotonic() - t_start, 2)
                return self._r(act, True, f"Match quota reached ({mq_snap.get('matches_started')}/{mq_snap.get('target_matches')}); wait_until stopped", d,
                               reason="match_quota_reached",
                               detail={"until": until, "polls": polls, "elapsed_s": elapsed, "matched": True, "quota_reached": True, "match_quota": mq_snap},
                               observation=raw_snap)
            if _is_matched(raw_snap):
                sid_cur = str((raw_snap.get("state") or {}).get("id") or "")
                # Require at least 2 frames for settlement when OCR/confirm is absent (anti white-flash false positive).
                eff_confirm = confirm_frames
                if sid_cur == StateID.SETTLEMENT.value and not (
                    str(raw_snap.get("ocr_summary") or "").strip()
                    or (raw_snap.get("modal") or {}).get("title")
                    or (raw_snap.get("buttons") or {}).get("confirm")
                ):
                    eff_confirm = max(2, eff_confirm)
                if match_streak == 0 or sid_cur == last_matched_sid:
                    match_streak += 1
                else:
                    match_streak = 1
                last_matched_sid = sid_cur
                if match_streak >= eff_confirm:
                    if want_hints and self._last_ctx is not None:
                        final_obs = self.observe(compact=want_compact, with_hints=True, lite=want_lite, fields=want_fields)
                    elif want_lite or want_fields:
                        final_obs = _apply_observe_projection(self._last_snapshot or raw_snap, compact=want_compact, lite=want_lite, fields=want_fields,
                                                              diagnostics_info=self._last_diagnostics)
                    else:
                        final_obs = raw_snap
                    elapsed = round(time.monotonic() - t_start, 2)
                    sid = str((final_obs.get("state") or {}).get("id") or "")
                    return self._r(act, True, f"等待完成 ({until} -> {sid}, 耗时 {elapsed:.1f}s / {polls} 次检测)", d,
                                   detail={"until": until, "polls": polls, "elapsed_s": elapsed, "matched": True,
                                           "confirmed_frames": match_streak, "state_id": sid},
                                   observation=final_obs)
                remaining_cf = deadline - time.monotonic()
                if remaining_cf <= 0.0:
                    break
                # Short confirmation wait so a transient flash expires before re-checking.
                self._last_frame_dhash = ""
                self._sleep_releasing_lock(min(0.6, poll_s, remaining_cf))
                continue
            match_streak = 0
            last_matched_sid = ""
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            # 关键：两次轮询之间的休眠必须释放 self._lock（仅单次 observe 持锁），
            # 否则 120s~600s 的长等待会完全卡死 /status 与 /config。
            self._sleep_releasing_lock(min(poll_s, remaining))
        elapsed = round(time.monotonic() - t_start, 2)
        out_obs = (_apply_observe_projection(self._last_snapshot or last_snap or {}, compact=want_compact, lite=want_lite, fields=want_fields,
                                             diagnostics_info=self._last_diagnostics)
                   if (last_snap is not None and (want_lite or want_fields)) else last_snap)
        return self._r(act, False, f"等待超时 ({until}, {elapsed:.1f}s / {polls} 次检测)", d, reason="timeout",
                       detail={"until": until, "polls": polls, "elapsed_s": elapsed, "matched": False, "timed_out": True},
                       observation=out_obs)

    def _act_focus(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        if d:
            return self._r("focus", True, "演练模式：模拟聚焦游戏窗口", d, detail={"dry_run": True})
        hwnd = self._executor.get_game_hwnd()
        if not hwnd:
            return self._r("focus", False, "未找到《崩坏：星穹铁道》游戏窗口", d, reason="window_not_found")
        # ShowWindow(SW_RESTORE) + SetForegroundWindow + 前台回读
        focused = bool(self._executor.focus_window(hwnd=hwnd))
        return self._r("focus", focused, "已聚焦游戏窗口" if focused else "聚焦游戏窗口失败", d, detail={"hwnd": int(hwnd),
                               "foreground": bool(self._executor.is_game_foreground(hwnd=hwnd))})

    def _act_batch(self, p: Dict[str, Any], d: bool, depth: int = 0) -> ActionResponse:
        act = "batch"
        if depth >= 1:
            return self._r(act, False, "禁止在 batch 内再嵌套 batch", d, reason="nested_batch_not_allowed")
        items = p.get("actions")
        if not isinstance(items, list) or not items:
            return self._r(act, False, "batch 缺少非空 actions 列表", d, reason="invalid_params")
        delay_s = max(0.0, min(2.0, float(p.get("delay_s", 0.22))))
        stop_on_err = bool(p.get("stop_on_error", True))
        # 移位句柄护栏：bag/mineral 按可见顺序连续编号，同批里拖走/拾取第一件后索引整体前移会导致后续错拖；
        # 未显式 allow_shifting_handles=True 时直接拒绝，固定槽位保持完全放行。
        if not bool(p.get("allow_shifting_handles", False)):
            shifting = self._detect_shifting_handle_batch(items)
            if shifting:
                return self._r(act, False, "batch 内出现多个移位句柄操作（" + "、".join(f"{k}:{v}" for k, v in shifting.items())
                               + "），拖走/拾取后背包与晶矿索引会前移导致后续错拖；"
                               "请拆分为多次 act 调用，或显式传 allow_shifting_handles=True 自担风险",
                               d, reason="shifting_handle_in_batch", detail={"shifting_handles": shifting})
        results: List[Dict[str, Any]] = []
        all_ok = True
        for i, sub in enumerate(items):
            if not isinstance(sub, dict):
                res = self._r("invalid", False, "动作项必须为对象", d).to_dict()
            else:
                sub_act = str(sub.get("action") or sub.get("action_type") or "").strip().lower().replace("-", "_")
                sub_params = sub.get("params") if isinstance(sub.get("params"), dict) else {
                    k: v for k, v in sub.items() if k not in ("action", "action_type", "dry_run")}
                res = self._dispatch_action_locked(sub_act, sub_params, d, depth=depth + 1).to_dict()
            results.append(res)
            if not res.get("ok", False):
                all_ok = False
                if stop_on_err:
                    break
            if i < len(items) - 1 and delay_s > 0.0 and not d:
                time.sleep(delay_s)
        return self._r(act, all_ok, f"批量执行 {len(results)}/{len(items)} 步" + ("（全部成功）" if all_ok else "（存在失败步）"),
                       d, detail={"results": results}, results=results, completed=len(results), total=len(items))

    def _act_buy(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "buy"
        handle = str(p.get("handle") or p.get("target") or p.get("from") or f"shop:{int(p.get('index', 0))}")
        target = self._resolve_target(handle)
        if not target:
            hud = (self._last_snapshot or {}).get("hud") or {}
            if bool(hud.get("is_modal", False)) and not bool(hud.get("shop_open", False)):
                return self._r(act, False, "当前处于弹窗界面（非商店），请改用 pick_card 选择 card:i 或 confirm 确认", d, reason="modal_active")
            if not bool(hud.get("shop_open", False)):
                return self._r(act, False, f"商店未展开，无法购买 {handle}（请先 toggle_shop 展开商店）", d, reason="shop_closed")
            return self._r(act, False, f"未找到商店槽位 {handle}（请先 observe）", d, reason="handle_not_found")
        if target.get("empty"):
            return self._r(act, False, f"商店槽位 {handle} 为空", d, reason="slot_empty")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        ok = click_target(self._executor, target, ctx=self._last_ctx)
        if ok and not d:
            self.ledger.record_shop_buy(str(target.get("name") or ""), cost=int(target.get("cost") or 1))
        return self._r(act, ok, f"购买 {handle} 【{target.get('name') or '未知'}】", d, reason="" if ok else "click_failed",
                       detail={"handle": handle, "name": target.get("name"), "center": target.get("center")})

    def _act_refresh(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act, idx = "refresh", int(p.get("index", 0))
        target = self._resolve_target(f"refresh:{idx}")
        if not target:
            return self._r(act, False, f"当前画面未检测到刷新按钮 refresh:{idx}", d, reason="button_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        ok = click_target(self._executor, target, ctx=self._last_ctx)
        return self._r(act, ok, f"点击刷新按钮 refresh:{idx}", d, reason="" if ok else "click_failed", detail={"target": target})

    def _act_buy_exp(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "buy_exp"
        target = self._resolve_target("btn:buy_exp")
        if not target:
            return self._r(act, False, "当前画面未检测到购买经验按钮 btn:buy_exp", d, reason="button_not_found")
        times = _coerce_int(p.get("times"), 1, lo=1, hi=30)
        if times is None:
            return self._r(act, False, f"Invalid buy_exp times: {p.get('times')!r}", d, reason="invalid_params")
        delay_s = _coerce_seconds(p.get("delay_s", p.get("delay")), 0.14, 0.03, 1.0)
        if delay_s is None:
            delay_s = 0.14
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        clicks_done = 0
        gold_note = ""
        for idx in range(times):
            if bool(getattr(self._executor, "is_fused", False)):
                return self._r(act, False, f"emergency_abort during buy_exp ({clicks_done}/{times})", d,
                               reason="emergency_abort", detail={"clicks_done": clicks_done, "requested_times": times})
            if idx > 0 and not d:
                cur_g = getattr(self.ledger, "current_gold", None)
                if cur_g is not None and int(cur_g) < 4:
                    gold_note = "stopped_early_insufficient_gold"
                    break
                time.sleep(delay_s)
            ok = click_target(self._executor, target, ctx=self._last_ctx)
            if not ok:
                if clicks_done == 0:
                    return self._r(act, False, "点击购买经验", d, reason="click_failed",
                                   detail={"target": target, "clicks_done": 0, "requested_times": times})
                break
            clicks_done += 1
            if not d:
                cur_gold = getattr(self.ledger, "current_gold", None)
                if cur_gold is None:
                    self.ledger.current_gold, gold_note = 0, "unknown_before_clamped_to_zero"
                else:
                    cur_i = max(0, int(cur_gold))
                    if cur_i >= 4:
                        self.ledger.current_gold = cur_i - 4
                    else:
                        gold_note = "insufficient_gold_no_deduction"
        detail: Dict[str, Any] = {
            "target": target,
            "clicks_done": clicks_done,
            "requested_times": times,
            "ledger_gold": getattr(self.ledger, "current_gold", None),
        }
        if gold_note:
            detail["gold_note"] = gold_note
        msg = "点击购买经验" if times == 1 else f"buy_exp x{clicks_done}/{times}"
        return self._r(act, clicks_done > 0, msg, d, reason="" if clicks_done > 0 else "click_failed", detail=detail)

    def _act_toggle_shop(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "toggle_shop"
        target = self._resolve_target("btn:gold")
        if not target:
            return self._r(act, False, "当前画面未检测到金币按钮 btn:gold", d, reason="button_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        ok = click_target(self._executor, target, ctx=self._last_ctx)
        settle_s = _coerce_seconds(p.get("settle_s", p.get("settle")), 0.35, 0.0, 1.0)
        if ok and not d:
            if settle_s and settle_s > 0.0:
                time.sleep(settle_s)
            self._last_frame_dhash = ""
        return self._r(act, ok, "点击金币开关商店", d, reason="" if ok else "click_failed",
                       detail={"target": target, "settle_s": settle_s})

    def _act_battle(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "battle"
        hud = (self._last_snapshot or {}).get("hud") or {}
        if self.match_quota.quota_reached and find_lobby_start_button(self._last_ctx) is not None:
            return self._r(act, False, "Match quota reached; blocked starting a new match", d,
                           skipped=True, reason="match_quota_reached", detail={"match_quota": self.match_quota.snapshot()})
        # --force 仅在演练模式生效：实机模式始终强制执行 in_action 守卫，
        # 移除用 force=True 绕过「行动中禁出战」红线的后门。
        if self._recompute_in_action() and (not bool(p.get("force", False)) or not d):
            return self._r(act, False, "当前处于敌方/我方行动中，已安全拦截出战点击", d, skipped=True, reason="in_action")
        target = self._resolve_target("btn:battle")
        if not target:
            return self._r(act, False, "当前画面未检测到出战按钮 btn:battle", d, reason="button_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        ok = click_target(self._executor, target, ctx=self._last_ctx)
        if ok and not d:
            self.ledger.record_combat_started(str(hud.get("stage") or ""))
        return self._r(act, ok, "点击出战", d, reason="" if ok else "click_failed", detail={"target": target})

    def _act_confirm(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "confirm"
        target = self._resolve_target("btn:confirm")
        if not target:
            return self._r(act, False, "当前画面未检测到确认按钮 btn:confirm", d, reason="button_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        ok = click_target(self._executor, target, ctx=self._last_ctx)
        return self._r(act, ok, f"点击确认按钮【{target.get('ocr') or '确认'}】", d, reason="" if ok else "click_failed", detail={"target": target})

    def _act_pick_card(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "pick_card"
        handle = str(p.get("handle") or p.get("target") or p.get("card") or f"card:{int(p.get('index', 0))}")
        target = self._resolve_target(handle)
        if not target:
            return self._r(act, False, f"未找到选项卡 {handle}", d, reason="handle_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        if not click_target(self._executor, target, ctx=self._last_ctx):
            return self._r(act, False, f"点击选项卡 {handle} 失败", d, reason="click_failed")
        confirmed = False
        if bool(p.get("confirm", False)):
            cbtn = self._resolve_target("btn:confirm")
            delay_s = max(0.05, min(1.0, float(p.get("delay_s", 0.2))))
            if cbtn:
                if not d:
                    time.sleep(delay_s)
                confirmed = bool(click_target(self._executor, cbtn, ctx=self._last_ctx))
            elif not d and self._has_live_frame_source() and self._recognizer is not None:
                # 某些弹窗（投资策略/主角选择）需先点卡片才亮出「确认选择」按钮，按需补扫一帧
                time.sleep(delay_s)
                post_frame = self._grab_post_drag_frame()
                if post_frame is not None:
                    try:
                        post_rep = self._recognizer.recognize(post_frame, run_ocr=True, run_metric=False)
                        post_ctx = PerceptionContext.from_recognizer_report(post_frame, post_rep)
                        post_cbtn = find_confirm_button_by_ocr(post_ctx) or find_modal_confirm_button(post_ctx)
                        if post_cbtn is not None:
                            _b, _c = normalize_box_center(post_cbtn)
                            confirmed = bool(click_target(self._executor, {"box": _b, "center": _c}, ctx=post_ctx))
                    except Exception:
                        pass
        return self._r(act, True, f"选择选项卡 {handle} 【{target.get('name') or target.get('ocr', '')[:20]}】"
                       + (" 并点击确认" if confirmed else ""), d, detail={"handle": handle, "confirmed": confirmed, "center": target.get("center")})

    def _act_deploy(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "deploy"
        src_h = str(p.get("from") or p.get("handle") or p.get("target") or f"bench:{int(p.get('bench', 0))}")
        dst_h = str(p.get("to") or p.get("dst") or "front")
        src, dst = self._resolve_target(src_h), self._resolve_target(dst_h)
        if not src:
            return self._r(act, False, f"未找到源槽位 {src_h}", d, reason="handle_not_found")
        if not dst:
            return self._r(act, False, f"未找到目标战场槽位 {dst_h}", d, reason="handle_not_found")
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
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, ctx = self._geom()
        ok, reason, _meta = self._drag_between(p, src, dst, "deploy", ctx, cap_w, cap_h)
        if ok and not d:
            self.ledger.record_deploy(str(src.get("name") or ""), tuple(src["center"]), tuple(dst["center"]), is_replacement=bool(dst.get("occupied", False)))
        detail_out: Dict[str, Any] = {"from": src.get("center"), "to": dst.get("center")}
        if pos_warning:
            detail_out["position_warning"] = pos_warning
        return self._r(act, ok, f"部署 {src_h}({src.get('name') or ''}) -> {dst.get('handle', dst_h)}"
                       + ("（未落地已拦截脏台账）" if reason == "drag_no_drop" else ""), d, reason=reason, detail=detail_out)

    def _act_swap(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "swap"
        a_h = str(p.get("a") or p.get("from") or p.get("src") or "")
        b_h = str(p.get("b") or p.get("to") or p.get("dst") or "")
        src, dst = self._resolve_target(a_h), self._resolve_target(b_h)
        if not src or not dst:
            return self._r(act, False, f"换位句柄无效: a={a_h}, b={b_h}", d, reason="handle_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, ctx = self._geom()
        ok, reason, _meta = self._drag_between(p, src, dst, "swap", ctx, cap_w, cap_h)
        if ok and not d:
            self.ledger.record_field_swap(tuple(src["center"]), tuple(dst["center"]), role_name=str(src.get("name") or ""))
        return self._r(act, ok, f"换位 {a_h}({src.get('name') or ''}) <-> {b_h}({dst.get('name') or ''})"
                       + ("（未落地已拦截脏台账）" if reason == "drag_no_drop" else ""), d, reason=reason, detail={"from": src.get("center"), "to": dst.get("center")})

    def _act_sell(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "sell"
        target_h = str(p.get("target") or p.get("handle") or p.get("from")
                       or (f"bench:{int(p['bench'])}" if p.get("bench") is not None else ""))
        src = self._resolve_target(target_h)
        if not src:
            return self._r(act, False, f"未找到出售目标槽位 {target_h}", d, reason="handle_not_found")
        role_name = str(src.get("name") or "").strip()
        if role_name:
            try:
                from core.decision.mechanics.traits import get_trait_registry

                if get_trait_registry().is_protected_from_sell(role_name):
                    return self._r(act, False, f"「{role_name}」受不可卖保护，已拦截出售", d, skipped=True, reason="protected_unit")
            except Exception:
                pass
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, ctx = self._geom()
        sell_pos = resolve_sell_anchor(ctx)
        ok, reason, meta = self._drag_between(p, src, {"center": list(sell_pos)}, "sell", ctx, cap_w, cap_h)
        if ok and not d:
            self.ledger.record_shop_sell(str(src.get("name") or ""), tuple(src["center"]))
        detail_sell: Dict[str, Any] = {"from": src.get("center"), "to": list(sell_pos)}
        if isinstance(meta.get("post_bag"), list):
            detail_sell["post_bag"] = meta["post_bag"]
        return self._r(act, ok, f"出售 {target_h}({src.get('name') or ''})"
                       + ("（未落地已拦截脏台账）" if reason == "drag_no_drop" else ""), d, reason=reason, detail=detail_sell)

    def _act_retract(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "retract"
        src_h = str(p.get("from") or p.get("handle") or p.get("target") or "").strip().lower()
        src = self._resolve_target(src_h)
        if not src:
            return self._r(act, False, f"未找到待下场单位 {src_h}", d, reason="handle_not_found")
        if not str(src.get("handle") or src_h).startswith(("front:", "back:")):
            return self._r(act, False, f"retract 仅支持场上单位句柄（front:i / back:i），收到 {src_h}", d, reason="invalid_source")
        if not bool(src.get("occupied", bool(src.get("name")))):
            return self._r(act, False, f"源槽位 {src_h} 为空，无需下场", d, reason="source_empty")
        dst_h = str(p.get("to") or p.get("dst") or "").strip().lower()
        if dst_h:
            dst = self._resolve_target(dst_h)
            if not dst:
                return self._r(act, False, f"未找到目标备战位 {dst_h}", d, reason="handle_not_found")
            if not str(dst.get("handle") or dst_h).startswith("bench:"):
                return self._r(act, False, f"retract 目标必须是备战席句柄（bench:j），收到 {dst_h}", d, reason="invalid_target")
        else:
            dst = self._first_empty_bench(exclude_handle=str(src.get("handle") or src_h))
            if not dst:
                return self._r(act, False, "备战席没有空位，无法将场上单位撤回", d, reason="no_empty_bench")
            dst_h = str(dst.get("handle") or "")
        if bool(dst.get("occupied", bool(dst.get("name")))):
            return self._r(act, False, f"目标备战位 {dst_h} 已有单位，禁止覆盖式下场", d, reason="bench_slot_occupied")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, ctx = self._geom()
        ok, reason, meta = self._drag_between(p, src, dst, "retract", ctx, cap_w, cap_h)
        if ok and not d:
            self._ledger_apply_retract(src, dst)
        detail_out: Dict[str, Any] = {"from": src.get("center"), "to": dst.get("center"), "bench_handle": dst_h}
        if meta.get("verification"):
            detail_out["verification"] = meta.get("verification")
        return self._r(act, ok, f"下场 {src_h}({src.get('name') or ''}) -> {dst_h}", d, reason=reason, detail=detail_out)

    def _act_set_protagonist(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "set_protagonist"
        src_h = str(p.get("from") or p.get("handle") or p.get("unit") or "").strip().lower()
        src = self._resolve_target(src_h)
        if not src:
            return self._r(act, False, f"未找到待置入主角位的单位 {src_h}", d, reason="handle_not_found")
        dst_h = str(p.get("to") or "protagonist:0").strip().lower()
        dst = self._resolve_target(dst_h)
        if not dst:
            return self._r(act, False, "当前画面没有 protagonist:0 主角位句柄（仅 protagonist_select 态可用）", d, reason="protagonist_slot_not_found")
        if str(src.get("handle") or src_h) == "protagonist:0":
            return self._r(act, False, "该单位已位于固定主角位", d, reason="already_protagonist")
        if not str(src.get("handle") or src_h).startswith(("front:", "back:")):
            return self._r(act, False, f"set_protagonist 仅支持场上单位句柄（front:i / back:i），收到 {src_h}", d, reason="invalid_source")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, ctx = self._geom()
        ok, reason, _meta = self._drag_between(p, src, dst, "swap", ctx, cap_w, cap_h)
        if ok and not d:
            self.ledger.record_deploy(str(src.get("name") or ""), tuple(src["center"]), tuple(dst["center"]), is_replacement=bool(dst.get("occupied", False)))
        detail_proto: Dict[str, Any] = {"from": src.get("center"), "to": dst.get("center")}
        if ok and (not d) and self._has_live_frame_source() and self._recognizer is not None:
            time.sleep(0.22)
            post_f = self._grab_post_drag_frame()
            if post_f is not None:
                try:
                    post_rep = self._recognizer.recognize(post_f, run_ocr=True, run_metric=False)
                    post_ctx = PerceptionContext.from_recognizer_report(post_f, post_rep)
                    post_cbtn = find_confirm_button_by_ocr(post_ctx) or find_modal_confirm_button(post_ctx)
                    p_sw, p_sh = get_ctx_resolution(post_ctx)
                    dlg = self._extract_confirm_dialog_info(post_ctx, sw=int(p_sw), sh=int(p_sh), confirm_det=post_cbtn, modal_cards=(), run_ocr=True)
                    if dlg.get("is_confirm_dialog"):
                        detail_proto["confirm_dialog_detected"] = True
                        detail_proto["modal_text"] = dlg.get("text", "")
                        if dlg.get("danger_warning"):
                            detail_proto["danger_warning"] = dlg["danger_warning"]
                except Exception:
                    pass
        return self._r(act, ok, f"主角位就位 {src_h}({src.get('name') or ''}) -> protagonist:0", d,
                       reason=reason, detail=detail_proto)

    def _act_equip(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "equip"
        bag_h = str(p.get("from") or p.get("handle") or p.get("item") or f"bag:{int(p.get('bag', 0))}")
        dst_h = str(p.get("to") or p.get("target") or p.get("dst") or "")
        src, dst = self._resolve_target(bag_h), self._resolve_target(dst_h)
        if not src or not dst:
            return self._r(act, False, f"穿戴装备句柄无效: from={bag_h}, to={dst_h}", d, reason="handle_not_found")
        item_name = str(src.get("name") or "").strip()
        role_name = str(dst.get("name") or "").strip()
        equipped_items = list(dst.get("items") or [])
        em = self._ensure_equip_manager()
        # 可点击宝箱/特殊道具必须走 click_item 点击开启，绝不能被拖拽（拖拽会误触其它目标）
        if is_clickable_special_item(item_name) or get_item_kind(item_name) == "clickable_box":
            return self._r(act, False, f"「{item_name}」属于可点击开启的特殊道具，请改用 click_item 点击开启，禁止拖拽", d, skipped=True, reason="use_click_item_instead")
        is_consumable_tool = self._is_consumable_tool(item_name)
        # 复用内置引擎同源规则守卫：随便骰子 / 特权 仅能穿戴给 0 件装备的角色（含散件合成路径）；
        # 消耗品工具（拆装扳手/重铸器/复制器/特权赋予卡 等）不占装备槽，必须放行零装备铁律。
        if (not is_consumable_tool) and ( not em.can_equip_item_on_role(item_name, role_name, equipped_items=equipped_items)):
            if em.requires_empty_equipment_slots(item_name) or em.slot_has_all_slot_item(equipped_items):
                return self._r(act, False, f"「{item_name}」仅能穿戴给 0 件装备的角色（随便骰子零装备铁律）", d, skipped=True, reason="slot_not_empty")
            return self._r(act, False, f"「{item_name}」不适用于角色「{role_name}」", d, skipped=True, reason="equip_not_allowed")
        if (not is_consumable_tool) and len(equipped_items) > 1 and em.is_basic_item(item_name):
            for existing_eq in equipped_items:
                if not em.is_basic_item(existing_eq):
                    continue
                product = em.synthesize_items(item_name, existing_eq)
                if product and em.requires_empty_equipment_slots(product):
                    return self._r(act, False, f"「{item_name}」与已有「{existing_eq}」将合成「{product}」，"
                                   "该装备要求角色装备槽为空（随便骰子零装备铁律）", d, skipped=True, reason="slot_not_empty")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, ctx = self._geom()
        ok, reason, meta = self._drag_between(p, src, dst, "equip", ctx, cap_w, cap_h)
        detail_eq: Dict[str, Any] = {
            "item": src.get("name"), "target_role": dst.get("name"),
            "from": src.get("center"), "to": dst.get("center"),
        }
        if isinstance(meta.get("post_bag"), list):
            detail_eq["post_bag"] = meta["post_bag"]
        return self._r(act, ok, f"拖拽 {bag_h}【{src.get('name') or ''}】-> {dst_h}【{dst.get('name') or ''}】"
                       + ("（未落地已拦截脏台账）" if reason == "drag_no_drop" else ""), d, reason=reason, detail=detail_eq)

    def _act_click_item(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "click_item"
        target_h = str(p.get("target") or p.get("handle") or p.get("from")
                       or (f"bench:{int(p['bench'])}" if p.get("bench") is not None
                           else f"bag:{int(p.get('bag', 0))}"))
        target = self._resolve_target(target_h)
        if not target:
            return self._r(act, False, f"未找到特殊物品槽位 {target_h}", d, reason="handle_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        ok = click_target(self._executor, target, ctx=self._last_ctx)
        return self._r(act, ok, f"点击开启特殊物品 {target_h}【{target.get('name') or ''}】", d, reason="" if ok else "click_failed",
                       detail={"handle": target_h, "name": target.get("name"), "center": target.get("center")})

    def _act_pickup_all_minerals(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        merged = dict(p)
        merged["all"] = True
        return self._act_pickup_mineral(merged, d)

    def _act_pickup_mineral(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "pickup_mineral"
        if bool(p.get("all", False)):
            fg = self._check_foreground_for_live_input(act, d)
            if fg:
                return fg
            delay_s = _coerce_seconds(p.get("delay_s", p.get("delay")), 0.14, 0.03, 1.0) or 0.14
            want_rescan = bool(p.get("rescan", False))
            total_picked = 0
            rescans_done = 0
            max_passes = 3 if (want_rescan and not d and self._has_live_frame_source()) else 1
            for pass_idx in range(max_passes):
                if pass_idx > 0:
                    time.sleep(0.28)
                    self._last_frame_dhash = ""
                    obs_re = self.observe(run_ocr=False, compact=True)
                    rescans_done += 1
                    if not obs_re.get("ok"):
                        break
                mineral_items = [
                    (k, v) for k, v in self._handle_targets.items()
                    if k.startswith("mineral:") and isinstance(v, dict) and v.get("center")
                ]
                mineral_items.sort(key=lambda kv: (float(kv[1]["center"][0]), kv[0]))
                if not mineral_items:
                    break
                pass_picked = 0
                for idx_m, (_mh, m_target) in enumerate(mineral_items):
                    if bool(getattr(self._executor, "is_fused", False)):
                        return self._r(act, False, f"emergency_abort during pickup_all ({total_picked} picked)", d,
                                       reason="emergency_abort", detail={"picked": total_picked, "rescans": rescans_done})
                    if idx_m > 0 and not d:
                        time.sleep(delay_s)
                    if click_target(self._executor, m_target, ctx=self._last_ctx):
                        total_picked += 1
                        pass_picked += 1
                if pass_picked == 0:
                    break
            if total_picked == 0:
                return self._r(act, False, "No drop_mineral targets found on screen", d,
                               reason="handle_not_found", detail={"picked": 0, "rescans": rescans_done})
            return self._r(act, True, f"pickup_all_minerals: picked={total_picked}, rescans={rescans_done}", d,
                           detail={"picked": total_picked, "rescans": rescans_done})
        target_h = str(p.get("handle") or p.get("target") or f"mineral:{int(p.get('index', 0))}")
        target = self._resolve_target(target_h)
        if not target:
            return self._r(act, False, f"当前画面未检测到掉落晶矿 {target_h}", d, reason="handle_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        ok = click_target(self._executor, target, ctx=self._last_ctx)
        return self._r(act, ok, f"拾取晶矿 {target_h}", d, reason="" if ok else "click_failed", detail={"center": target.get("center")})

    def _act_open_train_shop(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "open_train_shop"
        target = self._resolve_target("btn:special_shop")
        if not target:
            return self._r(act, False, "当前画面未检测到列车商店入口 btn:special_shop", d, reason="button_not_found")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        ok = click_target(self._executor, target, ctx=self._last_ctx)
        return self._r(act, ok, "点击打开列车商店", d, reason="" if ok else "click_failed", detail={"target": target})

    def _act_safe_exit(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "safe_exit"
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, ctx = self._geom()
        rx, ry = getattr(GLOBAL_SETTINGS.ui, "bench_zone_sell_left", (0.0475, 0.85))
        ax, ay = get_anchor_pos((float(rx), float(ry)), cap_w, cap_h)
        px, py = max(4, int(ax)), max(4, int(ay))
        ok = click_target(self._executor, {"center": (px, py), "box": [px - 12, py - 12, px + 12, py + 12]}, ctx=ctx)
        return self._r(act, ok, f"点击安全空位 ({px}, {py}) 退出弹窗", d, reason="" if ok else "click_failed", detail={"center": [px, py]})

    def _act_click(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "click"
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, _ctx = self._geom()
        if "box" in p and isinstance(p["box"], (list, tuple)) and len(p["box"]) >= 4:
            box = [float(v) for v in p["box"][:4]]
            if bool(p.get("normalized", False)):
                box = [float(v) for v in normalized_box_to_pixels(box, cap_w, cap_h)]
            rec = self._executor.click_box(box, cap_w=cap_w, cap_h=cap_h)
            skipped = bool(rec.get("skipped", False))
            return self._r(act, not skipped, f"区域点击 {box}", d, skipped=skipped, reason=self._normalize_skip_reason(rec.get("reason")), detail={"record": rec})
        if "x" not in p or "y" not in p:
            return self._r(act, False, "click 需要 x, y 或 box 参数", d, reason="invalid_params")
        x, y = float(p["x"]), float(p["y"])
        if bool(p.get("normalized", False)):
            x, y = (float(v) for v in get_anchor_pos((x, y), cap_w, cap_h))
        rec = self._executor.click(int(round(x)), int(round(y)), is_capture_coords=True, cap_w=cap_w, cap_h=cap_h)
        skipped = bool(rec.get("skipped", False))
        return self._r(act, not skipped, f"点击 ({int(round(x))}, {int(round(y))})", d, skipped=skipped,
                       reason=self._normalize_skip_reason(rec.get("reason")), detail={"record": rec})

    def _act_drag(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "drag"
        for k in ("x1", "y1", "x2", "y2"):
            if k not in p:
                return self._r(act, False, "drag 需要 x1, y1, x2, y2 参数", d, reason="invalid_params")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, _ctx = self._geom()
        x1, y1, x2, y2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
        if bool(p.get("normalized", False)):
            x1, y1 = (float(v) for v in get_anchor_pos((x1, y1), cap_w, cap_h))
            x2, y2 = (float(v) for v in get_anchor_pos((x2, y2), cap_w, cap_h))
        meta: Dict[str, Any] = {}
        ok = drag_safe(self._executor, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), cap_w, cap_h, result_out=meta)
        reason = "" if ok else self._normalize_skip_reason(meta.get("reason") or "drag_failed")
        return self._r(act, ok, f"拖拽 ({int(round(x1))},{int(round(y1))}) -> ({int(round(x2))},{int(round(y2))})", d, reason=reason)

    def _pointer_target(self, p: Dict[str, Any], act: str, d: bool) -> Tuple[Optional[Tuple[float, float]], Optional[ActionResponse]]:
        """hover/scroll 共用：句柄优先，其次归一化/像素坐标。"""
        cap_w, cap_h, _ctx = self._geom()
        handle = str(p.get("handle") or p.get("target") or "").strip().lower()
        if handle:
            target = self._resolve_target(handle)
            if not target:
                return None, self._r(act, False, f"未找到句柄 {handle}", d, reason="handle_not_found")
            try:
                return (float(target["center"][0]), float(target["center"][1])), None
            except (TypeError, ValueError, KeyError, IndexError):
                return None, self._r(act, False, f"句柄 {handle} 缺少有效中心坐标", d, reason="invalid_target")
        if p.get("x") is not None and p.get("y") is not None:
            px, py = float(p["x"]), float(p["y"])
            if bool(p.get("normalized", False)):
                px, py = (float(v) for v in get_anchor_pos((px, py), cap_w, cap_h))
            return (px, py), None
        return None, None

    def _act_hover(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "hover"
        pt, err = self._pointer_target(p, act, d)
        if err is not None:
            return err
        if pt is None:
            return self._r(act, False, "hover 需要 handle 句柄或 x, y 坐标", d, reason="invalid_params")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, _ctx = self._geom()
        hold_s = max(0.0, min(30.0, float(p.get("hold_s", p.get("hold", 0.0)) or 0.0)))
        rec = self._executor.move_to(int(round(pt[0])), int(round(pt[1])), hold_s=hold_s, is_capture_coords=True, cap_w=cap_w, cap_h=cap_h)
        skipped = bool(rec.get("skipped", False))
        return self._r(act, not skipped, f"悬停 ({int(round(pt[0]))}, {int(round(pt[1]))}) 保持 {hold_s:.2f}s", d,
                       skipped=skipped, reason=self._normalize_skip_reason(rec.get("reason")),
                       detail={"record": rec, "center": [int(round(pt[0])), int(round(pt[1]))], "hold_s": hold_s})

    def _act_scroll(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "scroll"
        raw_delta = p.get("delta")
        clicks_val = int(p.get("clicks", 0) or 0)
        if raw_delta is None and clicks_val == 0:
            return self._r(act, False, "scroll 需要 delta（滚轮单位）或 clicks（格数，正上负下）", d, reason="invalid_params")
        pt, err = self._pointer_target(p, act, d)
        if err is not None:
            return err
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        cap_w, cap_h, _ctx = self._geom()
        rec = self._executor.scroll(clicks=clicks_val, delta=None if raw_delta is None else int(raw_delta), x=None if pt is None else int(round(pt[0])),
                                    y=None if pt is None else int(round(pt[1])), is_capture_coords=True, cap_w=cap_w, cap_h=cap_h)
        skipped = bool(rec.get("skipped", False))
        return self._r(act, not skipped, f"滚轮滚动 delta={rec.get('delta')}", d, skipped=skipped, reason=self._normalize_skip_reason(rec.get("reason")),
                       detail={"record": rec, "anchor": rec.get("pos")})

    def _act_key(self, p: Dict[str, Any], d: bool) -> ActionResponse:
        act = "key"
        raw_k = str(p.get("key") or "").strip().lower()
        vk = _KEY_VK_MAP.get(raw_k)
        if vk is None:
            try:
                vk = int(raw_k, 0)
            except ValueError:
                return self._r(act, False, f"不支持的按键: {raw_k}", d, reason="invalid_key")
        fg = self._check_foreground_for_live_input(act, d)
        if fg:
            return fg
        rec = self._executor.press_key(vk)
        skipped = bool(rec.get("skipped", False))
        return self._r(act, not skipped, f"按键 {raw_k} (vk=0x{vk:X})", d, skipped=skipped,
                       reason=self._normalize_skip_reason(rec.get("reason")), detail={"vk": vk})

    # ------------------------------------------------------------------ 只读知识查询
    def _equipment_meta_map(self) -> Dict[str, Dict[str, Any]]:
        """equipment.json 名称 -> 原始条目（按 mtime 失效的只读缓存，避免热路径重复解析）。"""
        repo = get_data_repository()
        try:
            mtime = repo.get_mtime_ns("equipment.json")
        except Exception:
            mtime = None
        cache = self.__dict__.get("_equip_meta_cache")
        if cache is not None and cache[0] == mtime:
            return cache[1]
        raw = repo.get_json("equipment.json", default=[])
        meta: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, dict) and entry.get("name"):
                    meta[str(entry["name"]).strip()] = entry
        self._equip_meta_cache = (mtime, meta)
        return meta

    def _collect_recipe_pairs(self, cat: EquipmentCatalog) -> Dict[Any, str]:
        """汇总全量合成配方：SeasonAssetManager（含星徽配方）为主，EquipmentCatalog 散件表兜底。"""
        pairs: Dict[Any, str] = {}

        def _pair(a: Any, b: Any) -> Optional[Tuple[str, str]]:
            try:
                a_s, b_s = str(a).strip(), str(b).strip()
            except Exception:
                return None
            if not a_s or not b_s:
                return None
            return (a_s, b_s) if a_s <= b_s else (b_s, a_s)

        mgr = get_season_manager()
        for name, cfg in (getattr(mgr, "equipment", {}) or {}).items():
            for pair in (getattr(cfg, "recipes", ()) or ()):
                key = _pair(pair[0], pair[1])
                if key:
                    pairs.setdefault(key, str(name))
        for adv, comps in (getattr(cat, "advanced_to_components", {}) or {}).items():
            key = _pair(comps[0], comps[1]) if len(comps) >= 2 else None
            if key:
                pairs.setdefault(key, str(adv))
        if "财富宝钻" in (getattr(mgr, "equipment", {}) or {}):
            pairs.setdefault(tuple(sorted(("红钻", "蓝钻"))), "财富宝钻")
        return pairs

    def _item_components(self, item_name: str, cat: Optional[EquipmentCatalog] = None) -> List[List[str]]:
        """解析装备/星徽的全部合成原料组合（星徽回退 SeasonAssetManager recipes / source）。"""
        name = str(item_name or "").strip()
        if not name:
            return []
        catalog = cat or self._ensure_equip_catalog()
        variants: List[List[str]] = []
        direct = catalog.get_advanced_item_components(name)
        if direct:
            variants.append([str(direct[0]).strip(), str(direct[1]).strip()])
        mgr = get_season_manager()
        cfg = mgr.get_equipment(name) if mgr else None
        for pair in (getattr(cfg, "recipes", ()) or ()):
            try:
                a, b = str(pair[0]).strip(), str(pair[1]).strip()
            except (TypeError, IndexError):
                continue
            if a and b and [a, b] not in variants and [b, a] not in variants:
                variants.append([a, b])
        if not variants and cfg is not None:
            variants.extend(_parse_recipe_source(getattr(cfg, "raw_source", "")))
        return [v for v in variants if len(v) == 2 and all(v)]

    def _first_empty_bench(self, *, exclude_handle: str = "") -> Optional[Dict[str, Any]]:
        """返回首个空备战席句柄目标（按可见顺序），供 retract 自动选取落点。"""
        excluded = str(exclude_handle or "").strip().lower()
        cands = [(k, v) for k, v in self._handle_targets.items()
                 if k.startswith("bench:") and k != excluded
                 and not bool(v.get("occupied", bool(v.get("name"))))]
        if not cands:
            return None
        cands.sort(key=lambda kv: (float((kv[1].get("center") or [0, 0])[0]), kv[0]))
        return cands[0][1]

    def _ledger_apply_retract(self, src: Dict[str, Any], dst: Dict[str, Any]) -> None:
        """下场台账：清空场位 + 在目标备战位写入该单位（上场语义 record_deploy 不适用）。"""
        ledger = self.ledger

        def _slot_id_of(entry: Dict[str, Any]) -> int:
            # slot_id 允许为 0，绝不能用「x or -1」把 0 误判成缺失
            try:
                return int(entry.get("slot_id"))
            except (TypeError, ValueError):
                return -1

        src_slot_id, dst_slot_id = _slot_id_of(src), _slot_id_of(dst)
        role_name = str(src.get("name") or "").strip()
        star = int(src.get("star") or 1)
        instance_id = ""
        try:
            for slot in ledger.field_slots:
                if int(getattr(slot, "slot_id", -1)) == src_slot_id:
                    instance_id = str(getattr(slot, "instance_id", "") or "")
                    break
        except Exception:
            instance_id = ""
        if src_slot_id >= 0:
            ledger.update_field_slot(src_slot_id, role_name="", star=1, is_occupied=False, equipped_items=[])
        if dst_slot_id >= 0:
            ledger.update_bench_slot(dst_slot_id, role_name=role_name, star=star, is_occupied=True, instance_id=instance_id or None)
        try:
            ledger.current_pop = count_effective_population( ledger.field_slots, unit_pop_costs=getattr(ledger, "rule_unit_pop_costs", None))
        except Exception:
            pass
        notify = getattr(ledger, "_notify_board_changed", None)
        if callable(notify):
            try:
                notify()
            except Exception:
                pass

    @staticmethod
    def _detect_shifting_handle_batch(items: Sequence[Any]) -> Dict[str, int]:
        """统计同一批次内的移位型句柄（bag / mineral）出现次数，>1 即视为危险批次。"""
        counts: Dict[str, int] = {}
        for sub in items:
            if not isinstance(sub, dict):
                continue
            act_name = str(sub.get("action") or sub.get("action_type") or "").strip().lower().replace("-", "_")
            prm = sub.get("params") if isinstance(sub.get("params"), dict) else { k: v for k, v in sub.items() if k not in ("action", "action_type", "dry_run")}
            handles = {str(val).strip().lower() for val in prm.values()
                       if isinstance(val, str) and val.strip().lower().startswith(("bag:", "mineral:"))}
            has_bag = any(h.startswith("bag:") for h in handles)
            has_mineral = any(h.startswith("mineral:") for h in handles)
            if act_name == "equip" and not has_bag:
                bag_idx = _coerce_int(prm.get("bag", 0), 0)
                handles.add(f"bag:{0 if bag_idx is None else bag_idx}")
            elif act_name == "pickup_mineral" and not has_mineral:
                min_idx = _coerce_int(prm.get("index", 0), 0)
                handles.add(f"mineral:{0 if min_idx is None else min_idx}")
            elif act_name == "click_item" and "bag" in prm and "bench" not in prm and not has_bag:
                bag_idx = _coerce_int(prm.get("bag", 0), 0)
                handles.add(f"bag:{0 if bag_idx is None else bag_idx}")
            for h in handles:
                counts[h.split(":", 1)[0]] = counts.get(h.split(":", 1)[0], 0) + 1
        return {k: v for k, v in counts.items() if v > 1}

    def _is_consumable_tool(self, item_name: str) -> bool:
        """判定物品是否为「对角色使用但不占装备槽」的消耗品工具（投影仪/拆装扳手/重铸器类）。"""
        name = str(item_name or "").strip()
        if not name:
            return False
        if get_item_kind(name) == "consumable":
            return True
        return str((self._equipment_meta_map().get(name) or {}).get("category") or "").strip() == "消耗品"

    def _role_special_notes(self, role_name: str, role_traits: Any = None) -> List[str]:
        """角色特殊机制提示（升费/欢愉阿哈等），仅陈述 SSOT 事实，不替 Agent 决策。"""
        notes: List[str] = []
        traits = role_traits if isinstance(role_traits, dict) else {}
        if "阿哈" in str(role_name or ""):
            tiers = [t for t in (traits.get("tier_thresholds") or []) if isinstance(t, dict)]
            default_tier = traits.get("default_tier")
            if tiers:
                seg = "、".join(f"{int(t.get('min_stars') or 0)}★→T{int(t.get('tier') or 0)}" for t in tiers
                                if t.get("min_stars") is not None and t.get("tier") is not None)
                prefix = f"默认 T{int(default_tier)}" if default_tier is not None else "特殊升费机制"
                notes.append(f"星神★阿哈为特殊升费角色（{prefix}，欢愉体系）：累计星数 {seg}")
            else:
                notes.append("星神★阿哈为特殊升费角色，走欢愉体系，普通费用曲线不适用")
            notes.append("阿哈专属道具（阿哈小道具/阿哈·拆装扳手/阿哈·冶金炉/阿哈·特权赋予卡）"
                         "只服务阿哈升费，禁止当普通装备拖给其他角色")
            if traits.get("exclusive_items"):
                notes.append("阿哈专属道具白名单：" + "/".join(str(x) for x in traits["exclusive_items"]))
        elif traits:
            bits: List[str] = []
            for key, label in (("twin_group_id", "双生同体组"), ("summons_twin", "召唤影子角色"), ("preferred_row", "偏好站位"), ("bond_interaction", "特殊羁绊交互")):
                if traits.get(key):
                    bits.append(f"{label}={traits[key]}")
            if bits:
                notes.append("角色特殊机制：" + "；".join(bits))
        return notes

    def _ssot_rows(self, repo: Any, doc_name: str, http_kinds: bool = False) -> Any:
        return repo.get_json(doc_name, default={}) or {}

    def _wiki_rows(self, repo: Any, name: str, q: str) -> List[Dict[str, Any]]:
        """官方 wiki 侧（投资策略/环境）行整形与关键词过滤（返回全量行，分页由调用方切片）。"""
        rows: List[Dict[str, Any]] = []
        for it in (repo.get_json(name, default=[]) or []):
            if not isinstance(it, dict):
                continue
            info = it.get("basic_info") if isinstance(it.get("basic_info"), dict) else {}
            if not _kw_hit(q, it.get("title"), info.get("介绍"), info.get("类型"), info.get("来源"), it.get("filter_tags")):
                continue
            rows.append({"title": str(it.get("title") or "").strip(), "content_id": it.get("content_id"), "rarity": info.get("稀有度"), "source": info.get("来源"),
                         "description": str(info.get("介绍") or "").strip(), "url": str(it.get("url") or "").strip()})
        return rows

    @staticmethod
    def _slice_page(items: List[Any], offset: int, lim: int) -> Tuple[List[Any], bool]:
        off = max(0, int(offset or 0))
        page = items[off : off + lim]
        return page, (off + len(page)) < len(items)

    @staticmethod
    def _page_info(items: Sequence[Any], offset: int, lim: int) -> Dict[str, Any]:
        """次级数组的分页元信息：count/total/offset/limit/has_more（与主数组同一种语义）。"""
        off = max(0, int(offset or 0))
        total = len(items)
        page_len = len(list(items[off : off + lim]))
        return {"count": total, "total": total, "returned": page_len, "offset": off, "limit": int(lim),
                "has_more": (off + page_len) < total}

    def _query_extended_ssot(self, kind: str, *, name: str = "", bond: str = "", limit: int = 10, offset: int = 0) -> Optional[Dict[str, Any]]:
        """autochess/data 下扩展 SSOT 的只读查询（strategy/environment/halo/boss/affix/partner/special_rules/prior）。"""
        k = str(kind or "").strip().lower().replace("-", "_")
        if k not in _EXTENDED_QUERY_KINDS:
            return None
        handler = getattr(self, "_ssot_" + k, None)
        if handler is None:
            return None
        repo = get_data_repository()
        return handler(repo, str(name or bond or "").strip(), max(1, min(500, int(limit or 10))), max(0, int(offset or 0)))

    def _ssot_strategy(self, repo: Any, q: str, lim: int, off: int = 0) -> Dict[str, Any]:
        weights = self._ssot_rows(repo, "investment_strategy_weights.json")
        rows: List[Dict[str, Any]] = []
        for title, cfg in ((weights.get("by_title") or {}) if isinstance(weights, dict) else {}).items():
            if not isinstance(cfg, dict):
                continue
            rows.append({"title": str(title), "tier": cfg.get("tier"), "weight": cfg.get("weight"),
                         "rarity": cfg.get("rarity"), "category": cfg.get("category"), "source": cfg.get("source"),
                         "description": str(cfg.get("description") or "").strip(), "notes": str(cfg.get("notes") or "").strip()})
        matched = _sorted_by_weight([r for r in rows if _kw_hit(q, r.get("title"), r.get("description"), r.get("notes"), r.get("rarity"), r.get("source"))])
        page, has_more = self._slice_page(matched, off, lim)
        rule_rows: List[Dict[str, Any]] = []
        rules_doc = repo.get_yaml("high_impact_investment_rules.yaml", default={}) or {}
        for rule in (rules_doc.get("rules") or [] if isinstance(rules_doc, dict) else []):
            if not isinstance(rule, dict) or str(rule.get("source_type") or "") != "strategy":
                continue
            if not _kw_hit(q, rule.get("title"), rule.get("official_description"), rule.get("decision_notes"), rule.get("category")):
                continue
            rule_rows.append({"rule_id": rule.get("rule_id"), "title": rule.get("title"),
                              "category": rule.get("category"), "impact_level": rule.get("impact_level"),
                              "official_description": rule.get("official_description"), "decision_notes": rule.get("decision_notes")})
        # 次级数组（wiki / high_impact_rules）同样按 offset/limit 分页，并各自携带分页元信息
        wiki_all = self._wiki_rows(repo, "sr_wiki_investment_strategies.json", q)
        wiki_page, wiki_has_more = self._slice_page(wiki_all, off, lim)
        rule_page, rules_has_more = self._slice_page(rule_rows, off, lim)
        return {"ok": True, "kind": "strategy", "count": len(matched), "total": len(rows),
                "offset": off, "limit": lim, "has_more": bool(has_more or wiki_has_more or rules_has_more),
                "tier_summary": weights.get("tier_summary") if isinstance(weights, dict) else None, "strategies": page,
                "secondary_pagination": {"wiki": self._page_info(wiki_all, off, lim),
                                         "high_impact_rules": self._page_info(rule_rows, off, lim)},
                "wiki": wiki_page, "high_impact_rules": rule_page}

    def _ssot_environment(self, repo: Any, q: str, lim: int, off: int = 0) -> Dict[str, Any]:
        weights = self._ssot_rows(repo, "investment_environment_weights.json")
        rows: List[Dict[str, Any]] = []

        def _row(title: str, cfg: Dict[str, Any], id_key: str = "id") -> Dict[str, Any]:
            return {"title": str(title).strip(), "tier": cfg.get("tier"), "weight": cfg.get("weight"),
                    "rarity": cfg.get("rarity"), "category": cfg.get("category"), "description": str(cfg.get("desc") or cfg.get("description") or "").strip(),
                    "notes": str(cfg.get("notes") or "").strip(), "content_id": cfg.get(id_key)}

        def _keep(row: Dict[str, Any]) -> bool:
            return _kw_hit(q, row.get("title"), row.get("description"), row.get("notes"), row.get("category"), row.get("rarity"))

        for it in (weights.get("environments") or [] if isinstance(weights, dict) else []):
            if isinstance(it, dict):
                row = _row(it.get("title") or "", it)
                if _keep(row):
                    rows.append(row)
        if not rows:
            for title, cfg in ((weights.get("by_title") or {}) if isinstance(weights, dict) else {}).items():
                if isinstance(cfg, dict):
                    row = _row(title, cfg, id_key="content_id")
                    if _keep(row):
                        rows.append(row)
        sorted_rows = _sorted_by_weight(rows)
        page, has_more = self._slice_page(sorted_rows, off, lim)
        wiki_all = self._wiki_rows(repo, "sr_wiki_investment_environments.json", q)
        wiki_page, wiki_has_more = self._slice_page(wiki_all, off, lim)
        total = int(weights.get("total_count") or len(rows)) if isinstance(weights, dict) else len(rows)
        return {"ok": True, "kind": "environment", "count": len(rows), "total": total,
                "offset": off, "limit": lim, "has_more": bool(has_more or wiki_has_more),
                "tier_summary": weights.get("tier_summary") if isinstance(weights, dict) else None,
                "rarity_summary": weights.get("rarity_summary") if isinstance(weights, dict) else None,
                "category_summary": weights.get("category_summary") if isinstance(weights, dict) else None, "environments": page,
                "secondary_pagination": {"wiki": self._page_info(wiki_all, off, lim)},
                "wiki": wiki_page}

    def _ssot_halo(self, repo: Any, q: str, lim: int, off: int = 0) -> Dict[str, Any]:
        weights = self._ssot_rows(repo, "protagonist_halo_weights.json")
        by_title = (weights.get("by_title") or {}) if isinstance(weights, dict) else {}
        rules_doc = repo.get_yaml("protagonist_halo_rules.yaml", default={}) or {}
        raw_rules = (rules_doc.get("rules") or []) if isinstance(rules_doc, dict) else []
        note_items = ((self._ssot_rows(repo, "user_special_rule_notes.json").get("items")) or {})
        rule_by_halo: Dict[str, Dict[str, Any]] = {}
        for rule in raw_rules:
            if not isinstance(rule, dict):
                continue
            for key in (rule.get("halo_id"), rule.get("rule_id")):
                hk = str(key or "").strip()
                if hk:
                    rule_by_halo.setdefault(hk, rule)
        rows: List[Dict[str, Any]] = []
        for title, cfg in by_title.items():
            if not isinstance(cfg, dict):
                continue
            hid = str(cfg.get("halo_id") or "").strip()
            rule = rule_by_halo.get(hid)
            note = note_items.get(f"halo::{hid}") if isinstance(note_items, dict) else None
            row = {"title": str(title), "halo_id": hid or None, "tier": cfg.get("tier"),
                   "weight": cfg.get("weight"), "description": str(cfg.get("description") or "").strip(), "notes": str(cfg.get("notes") or "").strip(),
                   "suitable_roles": list(cfg.get("suitable_roles") or []), "suitable_bonds": list(cfg.get("suitable_bonds") or []),
                   "rule": dict(rule) if isinstance(rule, dict) else None, "user_note": dict(note) if isinstance(note, dict) else None}
            if _kw_hit(q, row.get("title"), row.get("description"), row.get("notes"), row.get("suitable_roles"),
                       row.get("suitable_bonds"), (rule or {}).get("decision_notes")):
                rows.append(row)
        unlisted = [dict(rule) for rule in raw_rules
                    if isinstance(rule, dict) and str(rule.get("halo_id") or "").strip() not in by_title
                    and _kw_hit(q, rule.get("title"), rule.get("decision_notes"))]
        page, has_more = self._slice_page(_sorted_by_weight(rows), off, lim)
        rule_page, rules_has_more = self._slice_page(unlisted, off, lim)
        total = int(weights.get("total_count") or len(rows)) if isinstance(weights, dict) else len(rows)
        return {"ok": True, "kind": "halo", "count": len(rows), "total": total, "offset": off, "limit": lim,
                "has_more": bool(has_more or rules_has_more),
                "default_satisfactory_weight": (weights.get("default_satisfactory_weight") if isinstance(weights, dict) else None),
                "secondary_pagination": {"rules_without_weight": self._page_info(unlisted, off, lim)},
                "halos": page, "rules_without_weight": rule_page}

    def _ssot_boss(self, repo: Any, q: str, lim: int, off: int = 0) -> Dict[str, Any]:
        bosses_doc = self._ssot_rows(repo, "bwiki_bosses.json")
        by_boss = (bosses_doc.get("by_boss_name") or {}) if isinstance(bosses_doc, dict) else {}
        by_group = (bosses_doc.get("by_group_name") or {}) if isinstance(bosses_doc, dict) else {}
        counter_doc = self._ssot_rows(repo, "boss_counters.json")
        counter_map = (counter_doc.get("bosses") or {}) if isinstance(counter_doc, dict) else {}
        try:
            from core.decision.boss_counter import resolve_boss_counter_profile
        except Exception:
            resolve_boss_counter_profile = None  # type: ignore[assignment]
        rows: List[Dict[str, Any]] = []
        for bname, info in by_boss.items():
            info_d = info if isinstance(info, dict) else {}
            if not _kw_hit(q, bname, info_d.get("raw_title"), info_d.get("groups")):
                continue
            counter: Optional[Dict[str, Any]] = None
            prof = None
            if resolve_boss_counter_profile is not None:
                try:
                    prof = resolve_boss_counter_profile(str(bname))
                except Exception:
                    prof = None
            if prof is not None:
                counter = {"boss_name": prof.boss_name, "group_name": prof.group_name, "severity": prof.severity, "mechanic_tags": list(prof.mechanic_tags),
                           "summary": prof.summary, "counter_bonds": list(prof.counter_bonds),
                           "counter_roles": list(prof.counter_roles), "avoid_bonds": list(prof.avoid_bonds),
                           "avoid_roles": list(prof.avoid_roles), "need_healer": bool(prof.need_healer), "need_cleanse": bool(prof.need_cleanse)}
            elif isinstance(counter_map.get(str(bname)), dict):
                counter = dict(counter_map[str(bname)])
            rows.append({"name": str(bname), "raw_title": info_d.get("raw_title"), "groups": list(info_d.get("groups") or []), "counter": counter})
        group_rows: List[Dict[str, Any]] = []
        for gname, info in by_group.items():
            if not isinstance(info, dict):
                continue
            if not _kw_hit(q, gname, info.get("boss_names"), info.get("elite_enemies"), info.get("normal_enemies")):
                continue
            group_rows.append({"group_name": str(gname), "boss_names": list(info.get("boss_names") or []),
                               "elite_enemies": list(info.get("elite_enemies") or []), "normal_enemies": list(info.get("normal_enemies") or [])})
        page, has_more = self._slice_page(rows, off, lim)
        group_page, groups_has_more = self._slice_page(group_rows, off, lim)
        total = int(bosses_doc.get("total_unique_bosses") or len(rows)) if isinstance(bosses_doc, dict) else len(rows)
        return {"ok": True, "kind": "boss", "count": len(rows), "total": total, "offset": off, "limit": lim,
                "has_more": bool(has_more or groups_has_more),
                "secondary_pagination": {"groups": self._page_info(group_rows, off, lim)},
                "bosses": page, "groups": group_page}

    def _ssot_affix(self, repo: Any, q: str, lim: int, off: int = 0) -> Dict[str, Any]:
        affix_doc = self._ssot_rows(repo, "bwiki_affixes.json")
        raw_affixes = (affix_doc.get("affixes") or []) if isinstance(affix_doc, dict) else []
        rows = [{"name": str(it.get("name") or "").strip(), "description": str(it.get("description") or "").strip()}
                for it in raw_affixes if isinstance(it, dict) and _kw_hit(q, it.get("name"), it.get("description"))]
        page, has_more = self._slice_page(rows, off, lim)
        return {"ok": True, "kind": "affix", "count": len(rows), "total": len(raw_affixes), "offset": off, "limit": lim, "has_more": has_more, "affixes": page}

    def _ssot_partner(self, repo: Any, q: str, lim: int, off: int = 0) -> Dict[str, Any]:
        rules_doc = repo.get_yaml("partner_rules.yaml", default={}) or {}
        raw_rules = (rules_doc.get("rules") or []) if isinstance(rules_doc, dict) else []
        variant_doc = self._ssot_rows(repo, "partner_variants.json")
        variants = (variant_doc.get("by_variant_id") or {}) if isinstance(variant_doc, dict) else {}
        rule_by_variant = {str(rule.get("variant_id") or "").strip(): rule for rule in raw_rules
                           if isinstance(rule, dict) and str(rule.get("variant_id") or "").strip()}
        rows: List[Dict[str, Any]] = []
        for vid, cfg in variants.items():
            if not isinstance(cfg, dict):
                continue
            rule = rule_by_variant.get(str(vid))
            row = {"variant_id": str(vid), "partner_name": str(cfg.get("partner_name") or "").strip(),
                   "display_label": str(cfg.get("display_label") or "").strip(), "decision_profile": cfg.get("decision_profile"),
                   "notes": str(cfg.get("notes") or "").strip(), "effect_keywords": list(cfg.get("effect_keywords") or []),
                   "rule": dict(rule) if isinstance(rule, dict) else None}
            if _kw_hit(q, row.get("partner_name"), row.get("display_label"), row.get("notes"), row.get("effect_keywords"), (rule or {}).get("decision_notes")):
                rows.append(row)
        extra_rules = [dict(rule) for rule in raw_rules
                       if isinstance(rule, dict) and str(rule.get("variant_id") or "").strip() not in variants
                       and _kw_hit(q, rule.get("display_label"), rule.get("partner_name"), rule.get("decision_notes"))]
        page, has_more = self._slice_page(rows, off, lim)
        extra_page, extra_has_more = self._slice_page(extra_rules, off, lim)
        return {"ok": True, "kind": "partner", "count": len(rows), "total": len(variants), "offset": off, "limit": lim,
                "has_more": bool(has_more or extra_has_more),
                "secondary_pagination": {"rules_without_variant": self._page_info(extra_rules, off, lim)},
                "partners": page, "rules_without_variant": extra_page}

    def _ssot_special_rules(self, repo: Any, q: str, lim: int, off: int = 0) -> Dict[str, Any]:
        """用户特殊规则备注 + 四类特殊多选权重表（全量可分页读取，包含茶歇 by_option）。"""
        notes_doc = self._ssot_rows(repo, "user_special_rule_notes.json")
        note_items = (notes_doc.get("items") or {}) if isinstance(notes_doc, dict) else {}
        custom_rules = (notes_doc.get("custom_rules") or []) if isinstance(notes_doc, dict) else []
        note_rows: List[Dict[str, Any]] = []
        for key, item in note_items.items():
            if not isinstance(item, dict):
                continue
            if not _kw_hit(q, item.get("title"), item.get("natural_rule"), item.get("category"), key):
                continue
            note_rows.append({"key": str(key), "category": item.get("category"), "item_id": item.get("item_id"),
                              "title": item.get("title"), "natural_rule": item.get("natural_rule"),
                              "status": item.get("status"), "priority": item.get("priority")})
        custom_rows = [dict(rule) for rule in custom_rules if isinstance(rule, dict)
                       and _kw_hit(q, rule.get("title"), rule.get("text"), rule.get("rule"), rule.get("notes"))]
        weight_files = (
            ("tea_break", "tea_break_weights.json", ("by_option", "by_name")),
            ("chimera_garden", "chimera_garden_weights.json", ("by_name",)),
            ("dreamweave", "dreamweave_weights.json", ("by_role",)),
            ("special_multi_select", "special_multi_select_weights.json", ("train_shop", "equipment_overrides", "ignored_panels", "danheng_bond_select")),
        )
        weight_summaries: Dict[str, Any] = {}
        weights_has_more = False
        for label, fname, map_keys in weight_files:
            doc = self._ssot_rows(repo, fname)
            entry: Dict[str, Any] = {"schema_version": doc.get("schema_version") if isinstance(doc, dict) else None,
                                     "description": doc.get("description") if isinstance(doc, dict) else None}
            if isinstance(doc, dict):
                for mk in map_keys:
                    sub = doc.get(mk)
                    if isinstance(sub, dict):
                        hits = [{"key": str(k), "value": v} for k, v in sub.items() if _kw_hit(q, k)]
                        page, sub_has_more = self._slice_page(hits, off, lim)
                        weights_has_more = weights_has_more or bool(sub_has_more)
                        entry[mk] = {"count": len(hits), "total": len(sub), "returned": len(page), "offset": off, "limit": lim, "has_more": sub_has_more, "items": page}
            weight_summaries[label] = entry
        note_page, notes_has_more = self._slice_page(note_rows, off, lim)
        custom_page, custom_has_more = self._slice_page(custom_rows, off, lim)
        return {"ok": True, "kind": "special_rules", "count": len(note_rows), "total": len(note_items),
                "offset": off, "limit": lim, "has_more": bool(notes_has_more or custom_has_more or weights_has_more),
                "secondary_pagination": {"custom_rules": self._page_info(custom_rows, off, lim)},
                "notes": note_page, "custom_rules": custom_page, "weights": weight_summaries}

    def _ssot_prior(self, repo: Any, q: str, lim: int, off: int = 0) -> Dict[str, Any]:
        """Read-only lookup of distilled self-play and modal synergy priors."""
        import json
        ml_dir = Path(get_data_dir()) / "ml" / "models"
        def _load_ml(fname: str) -> Dict[str, Any]:
            p = ml_dir / fname
            if not p.is_file():
                return {}
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}

        def _filter_map(raw: Any) -> Dict[str, Any]:
            if not isinstance(raw, dict):
                return {"count": 0, "total": 0, "offset": off, "limit": lim, "has_more": False, "items": []}
            pairs = [{"key": str(k), "value": v} for k, v in raw.items() if _kw_hit(q, k)]
            pairs.sort(key=lambda x: abs(float(x["value"])) if isinstance(x["value"], (int, float)) else 0.0, reverse=True)
            page, has_more = self._slice_page(pairs, off, lim)
            return {"count": len(pairs), "total": len(raw), "offset": off, "limit": lim, "has_more": has_more, "items": page}

        sp = _load_ml("self_play_prior.json")
        ms = _load_ml("modal_synergy_prior.json")
        return {
            "ok": True,
            "kind": "prior",
            "offset": off,
            "limit": lim,
            "self_play": {
                "source": sp.get("source"),
                "synced_at": sp.get("synced_at"),
                "metadata": sp.get("metadata"),
                "role_bias": _filter_map(sp.get("role_bias")),
                "bond_bias": _filter_map(sp.get("bond_bias")),
                "synergy_bias": _filter_map(sp.get("synergy_bias")),
                "combo_bias": _filter_map(sp.get("combo_bias")),
                "viable_low_cost_late_carries": list(sp.get("viable_low_cost_late_carries") or []),
                "weak_late_carry_roles": list(sp.get("weak_late_carry_roles") or []),
            },
            "modal_synergy": {
                "source": ms.get("source"),
                "synced_at": ms.get("synced_at"),
                "env_bias": _filter_map(ms.get("env_bias")),
                "strategy_bias": _filter_map(ms.get("strategy_bias")),
                "halo_bias": _filter_map(ms.get("halo_bias")),
                "env_bond_bias": _filter_map(ms.get("env_bond_bias")),
                "bond_strategy_bias": _filter_map(ms.get("bond_strategy_bias")),
                "bond_halo_bias": _filter_map(ms.get("bond_halo_bias")),
                "affix_bond_bias": _filter_map(ms.get("affix_bond_bias")),
                "affix_role_bias": _filter_map(ms.get("affix_role_bias")),
            },
        }

    def query(self, kind: str, *, name: str = "", bond: str = "", limit: int = 10, offset: int = 0, max_chars: Optional[int] = None) -> Dict[str, Any]:
        """只读查询赛季 SSOT 角色/羁绊/装备/合成树/官方攻略/跨局复盘记忆，供外部决策 Agent 参考。

        max_chars 仅对文本密集型 kind（lessons）生效，默认 1500 字严格控制上下文预算。
        """
        k = str(kind or "").strip().lower()
        mgr, repo, cat = get_season_manager(), get_data_repository(), self._ensure_equip_catalog()

        if k == "summary":
            recipe_pairs = self._collect_recipe_pairs(cat)
            return {"ok": True, "season": getattr(mgr, "season_id", "season_2"), "characters_count": len(getattr(mgr, "characters", {}) or {}),
                    "bonds_count": len(getattr(mgr, "bonds", {}) or {}), "equipment_count": len(getattr(mgr, "equipment", {}) or {}),
                    # 实际加载的配方总数（含星徽合成配方），绝不硬编码
                    "recipes_count": len(recipe_pairs) or len(cat.advanced_to_components), "recipes_count_equipment_only": len(cat.advanced_to_components),
                    "supported_query_kinds": list(_SUPPORTED_QUERY_KINDS)}

        if k == "role":
            q_name, q_bond = str(name or "").strip(), str(bond or "").strip()
            role_cls = repo.get_json("role_classifications.json", default={}) or {}
            # SSOT 外层包装兼容：文件结构为 {"valid_types": [...], "roles": {...}}
            role_map = role_cls.get("roles", role_cls) if isinstance(role_cls, dict) else {}
            if not isinstance(role_map, dict):
                role_map = {}
            valid_types = ([str(x).strip() for x in (role_cls.get("valid_types") or []) if str(x).strip()]
                           if isinstance(role_cls, dict) else [])
            try:
                traits_map = dict(mgr.get_role_traits() or {})
            except Exception:
                traits_map = {}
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
                    listed.append({"name": ch_obj.name, "cost": int(ch_obj.cost), "bonds": bl, "position": str(getattr(pm, "value", pm or "DUAL_ROLE")),
                                   "role_types": list(role_map.get(ch_obj.name) or []), "has_role_traits": bool(traits_map.get(ch_obj.name))})
                listed.sort(key=lambda x: (x["cost"], x["name"]))
                lim_r = max(1, min(500, int(limit or 10)))
                off_r = max(0, int(offset or 0))
                page_r, has_more_r = self._slice_page(listed, off_r, lim_r)
                return {"ok": True, "count": len(listed), "total": len(listed), "offset": off_r, "limit": lim_r, "has_more": has_more_r, "valid_role_types": valid_types, "roles": page_r}
            std = mgr.resolve_character_name(q_name) or q_name
            ch = mgr.get_character(std)
            if ch is None:
                cands = list(all_chars.keys())
                sub_hits = [c for c in cands if q_name.lower() in c.lower()]
                if len(sub_hits) == 1:
                    ch = mgr.get_character(sub_hits[0])
                else:
                    return {"ok": False, "error": f"未找到角色: {q_name}", "suggestions": sub_hits[:5] or difflib.get_close_matches(q_name, cands, n=5, cutoff=0.35)}
            bonds_list = list(getattr(ch, "multi_bonds", ()) or ())
            indep = getattr(ch, "independent_bond", None)
            if indep and indep not in bonds_list:
                bonds_list.append(str(indep))
            pos_mode = getattr(ch, "position_mode", None)
            role_traits = traits_map.get(ch.name)
            return {"ok": True, "role": { "name": ch.name, "cost": int(ch.cost), "bonds": bonds_list,
                "position": str(getattr(pos_mode, "value", pos_mode or "DUAL_ROLE")), "is_core_carry": bool(getattr(ch, "is_core_carry", False)),
                "role_types": list(role_map.get(ch.name) or []), "role_traits": dict(role_traits) if isinstance(role_traits, dict) else None,
                "special_notes": self._role_special_notes(ch.name, role_traits), "optimal_equipments": cat.get_character_optimal_equipments(ch.name),
                "official_recommended_items": cat.get_official_recommended_items(ch.name)[:8]}}

        if k == "bond":
            raw_bonds = repo.get_json("bonds.json", default=[])
            target = str(name or bond).strip()
            bond_cls = repo.get_json("bond_classifications.json", default={}) or {}
            # SSOT 外层包装兼容：文件结构为 {"valid_types": [...], "bonds": {...}}
            bond_map = bond_cls.get("bonds", bond_cls) if isinstance(bond_cls, dict) else {}
            if not isinstance(bond_map, dict):
                bond_map = {}
            entries = [e for e in (raw_bonds if isinstance(raw_bonds, list) else [])
                       if isinstance(e, dict) and e.get("name")]
            if not target:
                return {"ok": True, "count": len(entries), "bonds": [ {"name": str(e["name"]).strip(), "breakpoints": list(e.get("breakpoints") or []),
                     "classification": list(bond_map.get(str(e["name"]).strip()) or []), "member_count": len(e.get("characters") or [])} for e in entries]}
            matched = next((e for e in entries if str(e.get("name") or "").strip() == target), None)
            if matched is None:
                sub_entries = [e for e in entries if target.lower() in str(e.get("name") or "").strip().lower()]
                if len(sub_entries) == 1:
                    matched = sub_entries[0]
                else:
                    all_names = [str(e.get("name") or "").strip() for e in entries]
                    return {"ok": False, "error": f"未找到羁绊: {target}", "suggestions": [str(e["name"]).strip() for e in sub_entries[:5]]
                            or difflib.get_close_matches(target, all_names, n=5, cutoff=0.35)}
            bname = str(matched.get("name") or "").strip()
            return {"ok": True, "bond": { "name": bname, "breakpoints": list(matched.get("breakpoints") or []),
                "classification": list(bond_map.get(bname) or []),
                "tier_effects": [dict(t) for t in (matched.get("tier_effects") or []) if isinstance(t, dict)],
                "description": str(matched.get("description") or "").strip(), "base_weight": matched.get("base_weight"),
                "members": [{"name": m.get("name"), "cost": m.get("cost")}
                            for m in (matched.get("characters") or []) if isinstance(m, dict)]}}

        if k == "item":
            raw_q = str(name or "").strip()
            known = (set(cat.basic_items) | set(cat.advanced_items) | set(cat.equipment_weights.keys())
                     | set(cat.advanced_to_components.keys()) | set(cat.codex_item_to_roles.keys())
                     | set((getattr(mgr, "equipment", {}) or {}).keys()))
            eq_meta_map = self._equipment_meta_map()
            known.update(eq_meta_map.keys())
            if not raw_q:
                all_items = []
                for iname in sorted(known):
                    meta_i = eq_meta_map.get(iname) or {}
                    all_items.append({"name": iname, "kind": get_item_kind(iname), "category": str(meta_i.get("category") or "").strip() or None,
                                      "weight": cat.get_equipment_weight(iname), "is_basic": cat.is_basic_item(iname)})
                lim_i = max(1, min(500, int(limit or 10)))
                off_i = max(0, int(offset or 0))
                page_i, has_more_i = self._slice_page(all_items, off_i, lim_i)
                return {"ok": True, "kind": "item", "count": len(all_items), "total": len(all_items), "offset": off_i, "limit": lim_i, "has_more": has_more_i, "items": page_i}
            std = cat.resolve_equipment_name(raw_q) or raw_q
            if std not in known and not is_clickable_special_item(std):
                cands = sorted(known)
                sub_hits = [c for c in cands if raw_q.lower() in c.lower()]
                if len(sub_hits) == 1:
                    std = sub_hits[0]
                else:
                    return {"ok": False, "error": f"未找到装备: {raw_q}", "suggestions": sub_hits[:5] or difflib.get_close_matches(raw_q, cands, n=5, cutoff=0.35)}
            # 星徽（流派/阵营）配方只存在于 SeasonAssetManager 的 source/recipes，必须同源补齐
            comp_variants = self._item_components(std, cat)
            is_basic = cat.is_basic_item(std)
            meta = eq_meta_map.get(std) or {}
            try:
                emblem_bond = mgr.get_emblem_bond(std) if mgr else None
            except Exception:
                emblem_bond = None
            item_payload: Dict[str, Any] = { "name": std, "kind": get_item_kind(std), "category": str(meta.get("category") or "").strip() or None,
                "effect": str(meta.get("description") or "").strip()[:240] or None, "source": str(meta.get("source") or "").strip() or None,
                "weight": cat.get_equipment_weight(std), "is_basic": is_basic, "components": list(comp_variants[0]) if comp_variants else None,
                "recipe_variants": [list(c) for c in comp_variants] or None, "emblem_bond": emblem_bond,
                "recommended_characters": cat.get_official_recommended_roles(std)[:10], "role_constraints": get_equipment_role_constraints(std)}
            if is_basic:
                builds = [{"advanced": adv, "partner": cs[1] if cs[0] == std else cs[0], "weight": round(float(cat.get_equipment_weight(adv)), 2),
                           "recommended_characters": cat.get_official_recommended_roles(adv)[:3]}
                          for adv, cs in cat.advanced_to_components.items() if std in cs]
                builds.sort(key=lambda x: x["weight"], reverse=True)
                item_payload["builds_into"] = builds[: max(1, int(limit))]
            return {"ok": True, "item": item_payload}

        if k == "recipe":
            q = cat.resolve_equipment_name(name) or name
            if not q:
                all_pairs = list(cat.advanced_to_components.items())
                lim_rc = max(1, min(500, int(limit or 12)))
                off_rc = max(0, int(offset or 0))
                page_rc, has_more_rc = self._slice_page(all_pairs, off_rc, lim_rc)
                return {"ok": True, "kind": "recipe", "count": len(all_pairs), "total": len(all_pairs), "offset": off_rc, "limit": lim_rc, "has_more": has_more_rc,
                        "recipes": {adv: list(cs) for adv, cs in page_rc}}
            comps = cat.get_advanced_item_components(q)
            if comps:
                return {"ok": True, "advanced": q, "components": list(comps)}
            matches = [{"advanced": adv, "components": list(cs), "weight": cat.get_equipment_weight(adv)}
                       for adv, cs in cat.advanced_to_components.items() if q in cs]
            matches.sort(key=lambda x: x["weight"], reverse=True)
            return {"ok": True, "component": q, "builds_into": matches[: max(1, int(limit))]}

        if k == "guides":
            from core.ml.dataset_builder import is_achievement_farm_guide
            from core.ml.schema import load_lineup_records_jsonl

            guides_p = Path(get_data_dir()) / "ml" / "official_curated_lineups.jsonl"
            cache_key = str(guides_p)
            mtime_ns = guides_p.stat().st_mtime_ns if guides_p.is_file() else -1
            if (self._guides_cache is not None and self._guides_cache[0] == cache_key
                    and self._guides_cache[1] == mtime_ns):
                all_recs = self._guides_cache[2]
            else:
                all_recs = [g for g in load_lineup_records_jsonl(guides_p) if not is_achievement_farm_guide(g)]
                self._guides_cache = (cache_key, mtime_ns, all_recs)
            recs = list(all_recs)
            tb = str(bond or name).strip()
            if tb:
                recs = [g for g in recs if tb in (g.main_bond or "") or tb in (g.title or "")
                        or tb in (g.main_carries or ()) or tb in (g.roles or ())]
            recs.sort(key=lambda g: float(g.quality_weight or 0.0), reverse=True)
            out = [{"id": g.post_id, "title": g.title, "main_bond": g.main_bond, "support_bond": g.support_bond,
                    "main_carries": list(g.main_carries or []), "early_roles": list(g.get_stage_roles(1)),
                    "mid_roles": list(g.get_stage_roles(2)), "final_roles": list(g.get_stage_roles(3)), "equip_priority": list(g.core_equipments or [])[:6],
                    "quality_weight": round(float(g.quality_weight or 0.0), 2)}
                   for g in recs[max(0, int(offset or 0)) : max(0, int(offset or 0)) + max(1, min(500, int(limit or 10)))]]
            off_g = max(0, int(offset or 0))
            lim_g = max(1, min(500, int(limit or 10)))
            return {"ok": True, "count": len(out), "total": len(recs), "offset": off_g, "limit": lim_g, "has_more": (off_g + len(out)) < len(recs), "guides": out}

        if k == "kb":
            from core.agent_bridge.coach_monitor import query_s2_knowledge_base

            return query_s2_knowledge_base(section=str(name or bond or "").strip())

        if k == "dossier":
            from core.agent_bridge.coach_monitor import query_carry_dossier

            return query_carry_dossier(name=str(name or bond or "").strip())

        if k in ("blackbox_stats", "blackbox-stats", "stats"):
            from core.agent_bridge.coach_monitor import compute_blackbox_empirical_stats

            return compute_blackbox_empirical_stats()

        if k in ("lessons", "lesson", "memory", "memories"):
            return self._query_agent_lessons(name=name, bond=bond, limit=limit, max_chars=max_chars)

        extended = self._query_extended_ssot(k, name=name, bond=bond, limit=limit, offset=offset)
        if extended is not None:
            return extended
        return {"ok": False, "error": f"未知查询类型: {kind}（支持 " + "/".join(_SUPPORTED_QUERY_KINDS) + "）"}

    # ------------------------------------------------------------------ 跨局公共复盘记忆
    @staticmethod
    def _lessons_api() -> Dict[str, Any]:
        """懒加载 coach_monitor 导出的公共复盘记忆接口（缺失时返回空字典，绝不让 bridge 崩）。"""
        try:
            from core.agent_bridge import coach_monitor as cm
        except Exception:
            return {}
        return {name: getattr(cm, name) for name in
                ("read_agent_lessons", "record_agent_lesson", "prune_agent_lessons")
                if callable(getattr(cm, name, None))}

    @staticmethod
    def _lessons_unavailable(kind: str) -> Dict[str, Any]:
        return {"ok": False, "kind": kind, "reason": "lessons_api_unavailable", "error": ("公共复盘记忆接口尚未就绪：coach_monitor 未导出 "
                          "read_agent_lessons/record_agent_lesson/prune_agent_lessons")}

    @staticmethod
    def _shape_lessons_result(kind: str, res: Any) -> Dict[str, Any]:
        """把公共记忆层的返回统一整形为带 ok/kind 的字典，绝不改动其原始字段。"""
        if isinstance(res, dict):
            out = dict(res)
            out.setdefault("ok", True)
            out.setdefault("kind", kind)
            return out
        return {"ok": True, "kind": kind, "items": res}

    def _read_agent_lessons(self, *, query: str = "", limit: int = 15, max_chars: int = 1500) -> Dict[str, Any]:
        fn = self._lessons_api().get("read_agent_lessons")
        if fn is None:
            return self._lessons_unavailable("lessons")
        try:
            res = fn(query=str(query or ""), limit=int(limit), max_chars=int(max_chars))
        except TypeError:
            # 兼容公共记忆层尚未支持 max_chars 的中间态签名
            res = fn(query=str(query or ""), limit=int(limit))
        except Exception as exc:
            return {"ok": False, "kind": "lessons", "reason": "lessons_read_failed", "error": str(exc)}
        return self._shape_lessons_result("lessons", res)

    def _query_agent_lessons(self, *, name: str = "", bond: str = "", limit: int = 10, max_chars: Optional[int] = None) -> Dict[str, Any]:
        """跨局复盘经验查询：默认严格限制 1500 字，硬上限 2400 字（对齐公共记忆层契约）。"""
        q = str(name or bond or "").strip()
        lim = max(1, min(200, int(limit or 15)))
        try:
            budget = max(200, min(2400, int(max_chars if max_chars is not None else 1500)))
        except (TypeError, ValueError):
            budget = 1500
        out = self._read_agent_lessons(query=q, limit=lim, max_chars=budget)
        out["query"] = q
        # 不篡改记忆层实际生效的 max_chars：仅在缺失时回填本次请求预算
        out.setdefault("max_chars", budget)
        return out

    def _coach_record_lesson(self, p: Dict[str, Any]) -> Dict[str, Any]:
        fn = self._lessons_api().get("record_agent_lesson")
        if fn is None:
            return self._lessons_unavailable("record_lesson")
        raw_lesson = p.get("lesson", p.get("text", p.get("key_lessons", p.get("key_lesson"))))
        if isinstance(raw_lesson, (list, tuple)):
            raw_lesson = " / ".join(str(x).strip() for x in raw_lesson if str(x).strip())
        lesson_text = str(raw_lesson or "").strip()
        if not lesson_text:
            return {"ok": False, "kind": "record_lesson", "reason": "invalid_params", "error": "record_lesson 需要非空 lesson / text / key_lessons"}
        kwargs: Dict[str, Any] = { "match_id": str(p.get("match_id") or "").strip(),
            "primary_carry": str(p.get("primary_carry") or p.get("carry") or "").strip(), "main_bond": str(p.get("main_bond") or p.get("bond") or "").strip(),
            "outcome": str(p.get("outcome") or "").strip(), "rank_grade": str(p.get("rank_grade") or p.get("grade") or "").strip(),
            "pinned": bool(p.get("pinned", False))}
        try:
            res = fn(lesson_text, **kwargs)
        except TypeError:
            kwargs.pop("pinned", None)
            res = fn(lesson_text, **kwargs)
        except Exception as exc:
            return {"ok": False, "kind": "record_lesson", "reason": "lessons_write_failed", "error": str(exc)}
        return self._shape_lessons_result("record_lesson", res)

    def _coach_prune_lessons(self, p: Dict[str, Any]) -> Dict[str, Any]:
        fn = self._lessons_api().get("prune_agent_lessons")
        if fn is None:
            return self._lessons_unavailable("prune_lessons")
        raw_keep = p.get("keep", 10)
        try:
            keep = max(0, min(500, int(raw_keep if raw_keep is not None else 10)))
        except (TypeError, ValueError):
            keep = 10
        try:
            res = fn(keep=keep, match_id=str(p.get("match_id") or "").strip(), clear_non_pinned=bool(p.get("clear_non_pinned", False)))
        except Exception as exc:
            return {"ok": False, "kind": "prune_lessons", "reason": "lessons_prune_failed", "error": str(exc)}
        return self._shape_lessons_result("prune_lessons", res)

    # ------------------------------------------------------------------ LLM Coach & Monitor
    def coach(self, command: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """多模态 LLM 监考与实时战略指导入口（不修改 YOLO，复用清洗日志 + 里程碑截图 + 黑箱经验库）。"""
        from core.agent_bridge.coach_monitor import ( apply_coach_guidance_to_policy, clear_coach_guidance, compute_blackbox_empirical_stats,
            get_milestone_recorder, poll_coach_dashboard, record_coach_match, write_coach_guidance, )

        cmd = str(command or "").strip().lower().replace("-", "_")
        p = dict(params or {})

        if cmd == "poll":
            # 单一真源：直接复用 coach_monitor.poll_coach_dashboard，确保 /coach、CLI 与
            # 插件 cw_coach(poll) 三处返回同一结构（reading_policy / milestone_overview）。
            log_path = str(p.get("log_path") or "").strip()
            safe_log_path = None
            if log_path:
                safe_log_path, path_err = _resolve_safe_bridge_path(log_path)
                if path_err or safe_log_path is None:
                    return {"ok": False, "reason": "path_outside_project",
                            "error": f"log_path outside allowed project or temp directory: {log_path}"}
            since_seq_v = _coerce_int(p.get("since_seq", 0), 0, lo=0)
            since_off_v = _coerce_int(p.get("since_offset", 0), 0, lo=0)
            raw_limit = p.get("limit", p.get("log_limit", 60))
            limit_v = _coerce_int(raw_limit, 60, lo=1, hi=200)
            if since_seq_v is None or since_off_v is None or limit_v is None:
                return {"ok": False, "reason": "invalid_params", "error": "Invalid numeric parameter for coach poll"}
            return poll_coach_dashboard(match_id=str(p.get("match_id") or "").strip(),
                since_seq=since_seq_v, since_offset=since_off_v, limit=limit_v, log_path=safe_log_path)

        if cmd == "capture_milestone":
            tag = str(p.get("tag") or "manual_vlm").strip() or "manual_vlm"
            image_path = str(p.get("image_path") or "").strip()
            source, frame = "live", None
            if image_path:
                img_p, path_err = _resolve_safe_bridge_path(image_path)
                if path_err or img_p is None:
                    return {"ok": False, "reason": "path_outside_project",
                            "error": f"image_path outside allowed project or temp directory: {image_path}"}
                if not img_p.is_file():
                    return {"ok": False, "error": f"图片不存在: {image_path}"}
                frame = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
                source = f"file:{img_p}"
            else:
                frame, source = self._grab_live_frame()
            if frame is None:
                return {"ok": False, "error": f"未能捕获画面 ({source})", "source": source}
            hp = p.get("hp")
            hp_val = None
            if hp is not None:
                hp_val = _coerce_int(hp, 0)
                if hp_val is None:
                    return {"ok": False, "reason": "invalid_params", "error": f"Invalid hp parameter: {hp!r}"}
            entry = get_milestone_recorder().capture_explicit( frame, tag=tag, match_id=str(p.get("match_id") or "").strip(),
                state_id=str(p.get("state_id") or "manual").strip(), stage=str(p.get("stage") or "").strip(), hp=hp_val,
                reason=str(p.get("reason") or f"LLM 主动按需抓拍 ({tag})").strip(), allow_duplicate=True)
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

        if cmd in ("record_match", "stats", "blackbox_stats"):
            if cmd == "stats" or cmd == "blackbox_stats":
                return compute_blackbox_empirical_stats()
            return record_coach_match(p)

        if cmd == "lessons":
            lim_v = _coerce_int(p.get("limit", 15), 15, lo=1, hi=200)
            if lim_v is None:
                return {"ok": False, "reason": "invalid_params", "error": f"Invalid limit parameter: {p.get('limit')!r}"}
            return self._query_agent_lessons(name=str(p.get("query") or "").strip(), limit=lim_v,
                                             max_chars=p.get("max_chars"))
        if cmd == "record_lesson":
            return self._coach_record_lesson(p)
        if cmd == "prune_lessons":
            return self._coach_prune_lessons(p)
        return {"ok": False, "error": f"未知 coach 命令: {command}", "reason": "unknown_coach_command"}
