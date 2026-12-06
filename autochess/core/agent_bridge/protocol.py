# -*- coding: utf-8 -*-
"""protocol.py - Agent 决策层 <-> 插件感知/操控层 标准化 JSON 协议定义。"""
from __future__ import annotations
import hashlib, json, os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BRIDGE_SCHEMA_VERSION = "1.0.0"
#: 旧独立 Agent Bridge 守护进程（legacy，仅兼容既有契约单测与调试开关）
DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT = "127.0.0.1", 18766
#: 桌面端统一后端（FastAPI api_server.py，端口 18765）：Agent Bridge 的唯一生产托管入口。
UNIFIED_API_HOST, UNIFIED_API_PORT = "127.0.0.1", 18765
UNIFIED_AGENT_PREFIX = "/api/v1/agent"
#: 统一后端状态发现文件（含 host/port/pid/token），供 CLI 与插件自动发现端口与会话令牌
UNIFIED_API_STATE_FILENAME = "cw_api_server.json"
#: 跨端单一契约（contract/cw-bridge.v1.json）版本与实现标识。
CONTRACT_VERSION, BRIDGE_IMPL = "1.1.0", "python"
CONTRACT_FILENAME = "cw-bridge.v1.json"
#: 仓库根 = protocol.py -> core -> autochess -> <repo>
_DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[3] / "contract" / CONTRACT_FILENAME
_CONTRACT_CACHE: Dict[str, Any] = {}
_CONTRACT_DIGEST_CACHE: Dict[str, str] = {}

def get_unified_api_state_path() -> Path:
    """统一后端状态文件路径（与 daemon/cli 同源：<project_root>/logs/cw_api_server.json）。"""
    from core.infra.config import get_project_root
    return Path(get_project_root()) / "logs" / UNIFIED_API_STATE_FILENAME

def read_unified_api_state() -> Optional[Dict[str, Any]]:
    """读取统一后端状态文件；缺失/损坏一律返回 None，绝不抛异常。"""
    try:
        p = get_unified_api_state_path()
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
#: legacy 端口环境变量覆盖顺序（与 Node 插件 cli_plugin/dsh/index.js 完全一致）。
_LEGACY_PORT_ENV_VARS = ("CW_BRIDGE_PORT", "CW_DAEMON_PORT")


def _env_flag(name: str) -> bool:
    """读取布尔型环境变量（1/true/yes/on 视为真，其余一律假）。"""
    return str(os.environ.get(name) or "").strip().lower() in _TRUTHY_ENV


def legacy_daemon_enabled() -> bool:
    """旧独立 18766 守护进程开关：仅显式 CW_ALLOW_LEGACY_DAEMON=1 才允许探测/使用。"""
    return _env_flag("CW_ALLOW_LEGACY_DAEMON")


def get_legacy_daemon_port(default: int = DEFAULT_DAEMON_PORT) -> int:
    """legacy 守护进程端口：CW_BRIDGE_PORT / CW_DAEMON_PORT 环境变量覆盖（Node 端同序同名）。"""
    for name in _LEGACY_PORT_ENV_VARS:
        raw = str(os.environ.get(name) or "").strip()
        if not raw:
            continue
        try:
            port = int(raw)
        except (TypeError, ValueError):
            continue
        if 0 < port <= 65535:
            return port
    return int(default)


def get_legacy_daemon_host(default: str = DEFAULT_DAEMON_HOST) -> str:
    """legacy 守护进程地址：CW_BRIDGE_HOST / CW_DAEMON_HOST 环境变量覆盖（Node 端同序同名）。"""
    for name in ("CW_BRIDGE_HOST", "CW_DAEMON_HOST"):
        raw = str(os.environ.get(name) or "").strip()
        if raw:
            return raw
    return str(default)


def get_contract_path() -> Path:
    """契约文件路径（支持 CW_BRIDGE_CONTRACT 环境变量覆盖，便于灰度/测试）。"""
    override = os.environ.get("CW_BRIDGE_CONTRACT")
    return Path(override).expanduser() if override else _DEFAULT_CONTRACT_PATH

def _fallback_contract() -> Dict[str, Any]:
    """契约文件缺失时的最小内建契约（保证守护进程仍可启动并自报降级）。"""
    caps = {"ocr": True, "hints": True, "gallery": False, "coach": True, "overlay": True, "semantic_actions": True, "capture_backends": ["bitblt"]}
    return {"contract_id": "cw-bridge", "contract_version": CONTRACT_VERSION, "fallback": True,
            "capabilities": caps, "endpoints": [], "actions": [], "error_codes": {}}

def load_bridge_contract(force_reload: bool = False) -> Dict[str, Any]:
    """加载跨端契约（进程内缓存）；返回的 dict 视为只读，文件缺失时返回内建契约。"""
    key = str(get_contract_path())
    if not force_reload and key in _CONTRACT_CACHE:
        return _CONTRACT_CACHE[key]
    try:
        data = json.loads(get_contract_path().read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("contract root must be a JSON object")
    except (OSError, ValueError):
        data = _fallback_contract()
    _CONTRACT_CACHE[key] = data
    _CONTRACT_DIGEST_CACHE.pop(key, None)
    return data

def get_contract_digest(contract: Optional[Dict[str, Any]] = None) -> str:
    """确定性短指纹：规范化 JSON（sort_keys + 紧凑分隔符 + UTF-8）的 SHA-256 前 12 位。"""
    data = contract if isinstance(contract, dict) else load_bridge_contract()
    key = str(get_contract_path())
    if contract is None and key in _CONTRACT_DIGEST_CACHE:
        return _CONTRACT_DIGEST_CACHE[key]
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:12]
    if contract is None:
        _CONTRACT_DIGEST_CACHE[key] = digest
    return digest

def get_contract_capabilities() -> Dict[str, Any]:
    """契约声明的能力位图（ocr/hints/gallery/coach/overlay/...）。"""
    caps = load_bridge_contract().get("capabilities")
    return dict(caps) if isinstance(caps, dict) else {}

def get_contract_error_codes() -> List[str]:
    """规范错误码枚举（跨端统一错误语义）。"""
    codes = load_bridge_contract().get("error_codes")
    return sorted(codes.keys()) if isinstance(codes, dict) else []

def get_contract_action_names() -> List[str]:
    """契约声明的全部语义动作名（自检 / 漂移检测）。"""
    actions = load_bridge_contract().get("actions")
    if not isinstance(actions, list):
        return []
    return [str(a.get("name")) for a in actions if isinstance(a, dict) and a.get("name")]

def get_contract_query_kinds() -> List[str]:
    """契约声明的全部只读查询 kind（权威明细与 http_kinds 扁平镜像，优先读扁平镜像）。"""
    node = load_bridge_contract().get("query_kinds")
    if not isinstance(node, dict):
        return []
    flat = node.get("http_kinds")
    if isinstance(flat, list) and flat:
        return [str(k) for k in flat if k]
    kinds = node.get("kinds")
    if not isinstance(kinds, list):
        return []
    return [str(k.get("kind")) for k in kinds if isinstance(k, dict) and k.get("kind")]

def get_contract_handle_domains() -> List[str]:
    """契约声明的全部语义句柄域（front/back/bench/shop/bag/card/mineral/protagonist/btn）。"""
    handles = load_bridge_contract().get("handles")
    domains = handles.get("domains") if isinstance(handles, dict) else None
    return [str(d) for d in domains] if isinstance(domains, list) else []

@dataclass
class ObservationSnapshot:
    """单帧结构化游戏感知快照（面向外部决策 Agent 的紧凑 JSON 协议）。"""
    schema_version: str = BRIDGE_SCHEMA_VERSION
    frame_id: int = 0
    timestamp: float = 0.0
    source: str = "live"
    resolution: List[int] = field(default_factory=lambda: [1920, 1080])
    state: Dict[str, Any] = field(default_factory=dict)
    hud: Dict[str, Any] = field(default_factory=dict)
    board: Dict[str, List[Dict[str, Any]]] = field(default_factory=lambda: {"front": [], "back": []})
    bench: List[Dict[str, Any]] = field(default_factory=list)
    shop: List[Dict[str, Any]] = field(default_factory=list)
    bag: List[Dict[str, Any]] = field(default_factory=list)
    minerals: List[Dict[str, Any]] = field(default_factory=list)
    buttons: Dict[str, Any] = field(default_factory=dict)
    modal: Dict[str, Any] = field(default_factory=dict)
    ocr_summary: str = ""
    latency_ms: Dict[str, float] = field(default_factory=dict)
    annotated_image: Optional[str] = None
    hints: Optional[Dict[str, Any]] = None
    diagnostics: Optional[Dict[str, Any]] = None
    unknown_fallback: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        for key in ("annotated_image", "hints", "diagnostics", "unknown_fallback"):
            if out.get(key) is None:
                out.pop(key, None)
        return out

LITE_OBSERVE_FIELDS: Tuple[str, ...] = ( "state.id", "state.score", "hud.stage", "hud.gold", "hud.hp", "hud.current_pop",
    "hud.max_pop", "hud.in_action", "hud.is_modal", "hud.shop_open", "hud.modal_title", "hud.ocr", "hud.match_quota", )

_MISSING = object()

def project_snapshot_dict(snap: Dict[str, Any], fields: Sequence[str]) -> Dict[str, Any]:
    """按点路径列表对观测快照做投影裁剪（始终保留 ok/frame_id/unchanged 等元控制键）。"""
    out: Dict[str, Any] = {k: snap[k] for k in ("ok", "frame_id", "unchanged") if k in snap}
    if snap.get("diagnostics") is not None:
        out["diagnostics"] = snap["diagnostics"]
    if snap.get("unknown_fallback") is not None:
        out["unknown_fallback"] = snap["unknown_fallback"]
    for raw_path in fields:
        parts = [p for p in str(raw_path or "").strip().split(".") if p]
        if not parts:
            continue
        cur: Any = snap
        for seg in parts:
            if not (isinstance(cur, dict) and seg in cur):
                cur = _MISSING
                break
            cur = cur[seg]
        if cur is _MISSING:
            continue
        dst = out
        for seg in parts[:-1]:
            nxt = dst.get(seg)
            if not isinstance(nxt, dict):
                nxt = {}
                dst[seg] = nxt
            dst = nxt
        dst[parts[-1]] = cur
    return out

@dataclass
class ActionRequest:
    """外部 Agent 下发给操控层的语义化动作指令。"""
    action: str
    params: Dict[str, Any] = field(default_factory=dict)
    dry_run: Optional[bool] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActionRequest":
        act = str(data.get("action") or data.get("action_type") or "").strip().lower()
        params = data.get("params")
        if not isinstance(params, dict):
            params = {k: v for k, v in data.items() if k not in ("action", "action_type", "dry_run")}
        dry = data.get("dry_run")
        return cls(action=act, params=dict(params), dry_run=bool(dry) if dry is not None else None)

@dataclass
class ActionResponse:
    """插件操控层执行动作后的结构化回执。"""
    ok: bool
    action: str
    message: str = ""
    dry_run: bool = False
    skipped: bool = False
    reason: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)
    observation: Optional[Dict[str, Any]] = None
    results: Optional[List[Dict[str, Any]]] = None
    completed: Optional[int] = None
    total: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = { "ok": bool(self.ok), "action": self.action, "message": self.message,
            "dry_run": bool(self.dry_run), "skipped": bool(self.skipped), }
        if self.reason:
            out["reason"] = self.reason
        if self.detail:
            out["detail"] = self.detail
        if self.observation is not None:
            out["observation"] = self.observation
        if self.results is not None:
            out["results"] = self.results
        for key, val in (("completed", self.completed), ("total", self.total)):
            if val is not None:
                out[key] = int(val)
        return out

def round_box(box: Any) -> Optional[List[int]]:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in box[:4])
        return [x1, y1, x2, y2] if (x2 > x1 and y2 > y1) else None
    except (TypeError, ValueError):
        return None

def round_center(center: Any, box: Optional[List[int]] = None) -> List[int]:
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        try:
            cx, cy = int(round(float(center[0]))), int(round(float(center[1])))
            if cx > 0 or cy > 0:
                return [cx, cy]
        except (TypeError, ValueError):
            pass
    if box and len(box) >= 4:
        return [int(round((box[0] + box[2]) * 0.5)), int(round((box[1] + box[3]) * 0.5))]
    return [0, 0]

def normalize_box_center(det: Dict[str, Any]) -> Tuple[Optional[List[int]], List[int]]:
    b = round_box(det.get("box"))
    return b, round_center(det.get("center"), box=b)

__all__ = [ "BRIDGE_SCHEMA_VERSION", "BRIDGE_IMPL", "CONTRACT_VERSION", "CONTRACT_FILENAME",
    "DEFAULT_DAEMON_HOST", "DEFAULT_DAEMON_PORT", "UNIFIED_API_HOST", "UNIFIED_API_PORT",
    "UNIFIED_AGENT_PREFIX", "UNIFIED_API_STATE_FILENAME", "get_unified_api_state_path",
    "legacy_daemon_enabled", "get_legacy_daemon_port", "get_legacy_daemon_host",
    "read_unified_api_state", "get_contract_path", "load_bridge_contract", "get_contract_digest",
    "get_contract_capabilities", "get_contract_error_codes", "get_contract_action_names",
    "get_contract_query_kinds", "get_contract_handle_domains", "LITE_OBSERVE_FIELDS",
    "ObservationSnapshot", "ActionRequest", "ActionResponse", "project_snapshot_dict", "round_box", "round_center", "normalize_box_center",
]
