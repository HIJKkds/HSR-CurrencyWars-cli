from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from core.infra.config import get_data_dir
from core.state_machine.scene_features import (
    SCENE_FEATURE_DIM,
    SCENE_FEATURE_SCHEMA_VERSION,
    infer_affordance_from_agent_action,
    state_to_affordance,
)

logger = logging.getLogger("ScreenDistillRecorder")

DEFAULT_MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB soft cap


def default_distill_log_path() -> Path:
    return Path(get_data_dir()) / "ml" / "screen_state_distill.jsonl"


def _quantized_feature_sig(features: Sequence[float]) -> str:
    arr = np.asarray(features, dtype=np.float32)
    q = np.round(arr * 20.0).astype(np.int16).tobytes()
    return hashlib.sha1(q).hexdigest()[:12]


class ScreenDistillRecorder:
    """Zero-overhead passive collector for Agent-to-Local & Shadow-Disagreement samples."""

    def __init__(
        self,
        log_path: Optional[Path | str] = None,
        *,
        enabled: bool = True,
        min_interval_s: float = 2.0,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        self.log_path: Path = Path(log_path) if log_path is not None else default_distill_log_path()
        self.enabled: bool = bool(enabled)
        self.min_interval_s: float = float(min_interval_s)
        self.max_file_bytes: int = int(max_file_bytes)
        self._lock = threading.Lock()
        self._last_sig: str = ""
        self._last_write_ts: float = 0.0
        self._last_shadow_by_pair: Dict[str, float] = {}
        self._written_count: int = 0

    @property
    def written_count(self) -> int:
        return self._written_count

    def _append_record(self, rec: Dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self.log_path.exists() and self.log_path.stat().st_size >= self.max_file_bytes:
                return False
            line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            self._written_count += 1
            return True
        except Exception as exc:
            logger.debug("Distill record write skipped: %s", exc)
            return False

    def record_shadow_event(
        self,
        *,
        features: np.ndarray,
        rule_state: str,
        rule_score: float,
        router_pred: Dict[str, Any],
        yolo_counts: Optional[Dict[str, int]] = None,
        source: str = "local_shadow",
    ) -> bool:
        """Record only shadow disagreements or high-entropy frames (throttled)."""
        if not self.enabled or features is None or len(features) != SCENE_FEATURE_DIM:
            return False
        r_state = str(router_pred.get("state_id") or "unknown")
        entropy = float(router_pred.get("entropy") or 0.0)
        is_disagreement = (r_state != rule_state)
        is_uncertain = (entropy >= 0.55)
        if not is_disagreement and not is_uncertain:
            return False

        now = time.time()
        pair_key = f"{rule_state}->{r_state}"
        sig = _quantized_feature_sig(features)
        with self._lock:
            if sig == self._last_sig and (now - self._last_write_ts) < max(6.0, self.min_interval_s * 3.0):
                return False
            last_pair_ts = self._last_shadow_by_pair.get(pair_key, 0.0)
            if (now - last_pair_ts) < self.min_interval_s:
                return False
            self._last_sig = sig
            self._last_write_ts = now
            self._last_shadow_by_pair[pair_key] = now
            rec = {
                "schema": SCENE_FEATURE_SCHEMA_VERSION,
                "ts": round(now, 3),
                "source": source,
                "kind": "shadow_disagreement" if is_disagreement else "shadow_uncertain",
                "sig": sig,
                "rule_state": rule_state,
                "rule_score": round(float(rule_score), 4),
                "router_state": r_state,
                "router_conf": round(float(router_pred.get("confidence") or 0.0), 4),
                "router_entropy": round(entropy, 4),
                "router_affordance": str(router_pred.get("affordance") or "abstain_unknown"),
                "yolo_counts": dict(yolo_counts or {}),
                "features": [round(float(v), 5) for v in features],
            }
            return self._append_record(rec)

    def record_agent_action_feedback(
        self,
        *,
        features: np.ndarray,
        rule_state: str,
        rule_score: float,
        router_pred: Optional[Dict[str, Any]],
        agent_action: str,
        action_params: Optional[Dict[str, Any]] = None,
        action_ok: bool = True,
        was_unknown_fallback: bool = False,
        yolo_counts: Optional[Dict[str, int]] = None,
    ) -> bool:
        """Record an Agent-verified interaction pair for Agent -> Local distillation."""
        if not self.enabled or not action_ok or features is None or len(features) != SCENE_FEATURE_DIM:
            return False
        inferred_aff = infer_affordance_from_agent_action(agent_action, action_params, rule_state=rule_state)
        if rule_state in ("lobby", "settlement", "boss_preview") and str(agent_action).strip().lower() in ("battle", "advance", "confirm", "click"):
            inferred_aff = "confirm_advance"
        if inferred_aff is None and not was_unknown_fallback:
            return False

        now = time.time()
        sig = _quantized_feature_sig(features)
        with self._lock:
            if sig == self._last_sig and (now - self._last_write_ts) < self.min_interval_s:
                return False
            self._last_sig = sig
            self._last_write_ts = now
            rp = router_pred or {}
            rec = {
                "schema": SCENE_FEATURE_SCHEMA_VERSION,
                "ts": round(now, 3),
                "source": "agent_bridge",
                "kind": "agent_unknown_resolution" if was_unknown_fallback else "agent_action_verified",
                "sig": sig,
                "rule_state": rule_state,
                "rule_score": round(float(rule_score), 4),
                "router_state": str(rp.get("state_id") or ""),
                "router_conf": round(float(rp.get("confidence") or 0.0), 4),
                "router_entropy": round(float(rp.get("entropy") or 0.0), 4),
                "agent_action": str(agent_action),
                "inferred_affordance": inferred_aff or state_to_affordance(rule_state),
                "was_unknown_fallback": bool(was_unknown_fallback),
                "yolo_counts": dict(yolo_counts or {}),
                "features": [round(float(v), 5) for v in features],
            }
            return self._append_record(rec)


_RECORDER_LOCK = threading.Lock()
_RECORDER_SINGLETON: Optional[ScreenDistillRecorder] = None


def get_screen_distill_recorder() -> ScreenDistillRecorder:
    global _RECORDER_SINGLETON
    if _RECORDER_SINGLETON is None:
        with _RECORDER_LOCK:
            if _RECORDER_SINGLETON is None:
                _RECORDER_SINGLETON = ScreenDistillRecorder()
    return _RECORDER_SINGLETON


__all__ = [
    "ScreenDistillRecorder",
    "default_distill_log_path",
    "get_screen_distill_recorder",
]
