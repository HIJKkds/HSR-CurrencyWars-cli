# -*- coding: utf-8 -*-
"""
core/agent_bridge/protocol.py - Agent 决策层 <-> 插件感知/操控层 标准化 JSON 协议定义
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

BRIDGE_SCHEMA_VERSION = "1.0.0"
DEFAULT_DAEMON_HOST = "127.0.0.1"
DEFAULT_DAEMON_PORT = 18766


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

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        if self.annotated_image is None:
            out.pop("annotated_image", None)
        if self.hints is None:
            out.pop("hints", None)
        if self.diagnostics is None:
            out.pop("diagnostics", None)
        return out


LITE_OBSERVE_FIELDS: Tuple[str, ...] = (
    "state.id",
    "state.score",
    "hud.stage",
    "hud.gold",
    "hud.hp",
    "hud.current_pop",
    "hud.max_pop",
    "hud.in_action",
    "hud.is_modal",
    "hud.shop_open",
    "hud.modal_title",
    "hud.ocr",
)


def project_snapshot_dict(
    snap: Dict[str, Any],
    fields: Sequence[str],
) -> Dict[str, Any]:
    """按点路径列表对观测快照做投影裁剪（始终保留 ok/frame_id/unchanged 等元控制键）。"""
    out: Dict[str, Any] = {}
    for meta_k in ("ok", "frame_id", "unchanged"):
        if meta_k in snap:
            out[meta_k] = snap[meta_k]
    if "diagnostics" in snap and snap["diagnostics"] is not None:
        out["diagnostics"] = snap["diagnostics"]

    for raw_path in fields:
        path = str(raw_path or "").strip()
        if not path:
            continue
        parts = [p for p in path.split(".") if p]
        if not parts:
            continue
        cur: Any = snap
        found = True
        for seg in parts:
            if isinstance(cur, dict) and seg in cur:
                cur = cur[seg]
            else:
                found = False
                break
        if not found:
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
            params = {
                k: v
                for k, v in data.items()
                if k not in ("action", "action_type", "dry_run")
            }
        dry_run = data.get("dry_run")
        return cls(
            action=act,
            params=dict(params),
            dry_run=None if dry_run is None else bool(dry_run),
        )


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
        out: Dict[str, Any] = {
            "ok": bool(self.ok),
            "action": self.action,
            "message": self.message,
            "dry_run": bool(self.dry_run),
            "skipped": bool(self.skipped),
        }
        if self.reason:
            out["reason"] = self.reason
        if self.detail:
            out["detail"] = self.detail
        if self.observation is not None:
            out["observation"] = self.observation
        if self.results is not None:
            out["results"] = self.results
        if self.completed is not None:
            out["completed"] = int(self.completed)
        if self.total is not None:
            out["total"] = int(self.total)
        return out


def round_box(box: Any) -> Optional[List[int]]:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in box[:4])
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]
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
    c = round_center(det.get("center"), box=b)
    return b, c


__all__ = [
    "BRIDGE_SCHEMA_VERSION",
    "DEFAULT_DAEMON_HOST",
    "DEFAULT_DAEMON_PORT",
    "LITE_OBSERVE_FIELDS",
    "ObservationSnapshot",
    "ActionRequest",
    "ActionResponse",
    "project_snapshot_dict",
    "round_box",
    "round_center",
    "normalize_box_center",
]
