from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.infra.config import get_data_dir
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.scene_features import (
    AFFORDANCE_LABELS,
    SCENE_FEATURE_DIM,
    STATE_LABELS,
    extract_scene_features,
)

logger = logging.getLogger("ScreenStateRouter")

_DEFAULT_ABSTAIN_CONF = 0.45
_DEFAULT_MAX_ENTROPY = 0.72


@dataclass(frozen=True)
class RouterPrediction:
    state_id: StateID
    raw_top_state: StateID
    confidence: float
    entropy: float
    affordance: str
    affordance_confidence: float
    abstained: bool
    top_candidates: Tuple[Tuple[str, float], ...]
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_id": self.state_id.value,
            "raw_top_state": self.raw_top_state.value,
            "confidence": round(float(self.confidence), 4),
            "entropy": round(float(self.entropy), 4),
            "affordance": self.affordance,
            "affordance_confidence": round(float(self.affordance_confidence), 4),
            "abstained": bool(self.abstained),
            "top_candidates": [
                {"id": sid, "prob": round(float(p), 4)} for sid, p in self.top_candidates
            ],
            "latency_ms": round(float(self.latency_ms), 3),
        }


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(0.05, float(temperature))
    scaled = logits.astype(np.float64) / t
    shifted = scaled - float(np.max(scaled))
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 0.0 or not math.isfinite(denom):
        return np.full_like(logits, 1.0 / max(1, logits.size), dtype=np.float64)
    return exps / denom


def _norm_entropy(probs: np.ndarray) -> float:
    n = max(2, int(probs.size))
    p = np.clip(probs, 1e-12, 1.0)
    h = -float(np.sum(p * np.log(p)))
    return float(max(0.0, min(1.0, h / math.log(n))))


def _parse_state_id(name: str) -> StateID:
    try:
        return StateID(name)
    except ValueError:
        return StateID.UNKNOWN


def default_router_model_path() -> Path:
    return Path(get_data_dir()) / "ml" / "models" / "screen_state_router.onnx"


class ScreenStateRouter:
    """Lightweight ONNX dual-head screen state & affordance router (<1ms CPU)."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        *,
        abstain_confidence: Optional[float] = None,
        max_entropy: Optional[float] = None,
    ) -> None:
        self.model_path: Path = Path(model_path) if model_path is not None else default_router_model_path()
        self.meta_path: Path = self.model_path.with_suffix(".meta.json")
        self._explicit_abstain_conf: Optional[float] = (
            float(abstain_confidence) if abstain_confidence is not None else None
        )
        self._explicit_max_entropy: Optional[float] = (
            float(max_entropy) if max_entropy is not None else None
        )
        self.abstain_confidence: float = (
            self._explicit_abstain_conf if self._explicit_abstain_conf is not None else _DEFAULT_ABSTAIN_CONF
        )
        self.max_entropy: float = (
            self._explicit_max_entropy if self._explicit_max_entropy is not None else _DEFAULT_MAX_ENTROPY
        )
        self.temperature: float = 1.0
        self.state_labels: Tuple[str, ...] = STATE_LABELS
        self.affordance_labels: Tuple[str, ...] = AFFORDANCE_LABELS
        self.feature_dim: int = SCENE_FEATURE_DIM
        self.model_version: str = "unloaded"
        self._session: Any = None
        self._input_name: str = "features"
        self._load_attempted: bool = False
        self._load_error: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def is_available(self) -> bool:
        self._ensure_loaded()
        return self._session is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        with self._lock:
            if self._load_attempted:
                return
            try:
                if not self.model_path.exists():
                    self._load_error = "model_not_found"
                    return
                try:
                    if self.meta_path.exists():
                        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                        self.temperature = float(meta.get("temperature", 1.0) or 1.0)
                        if self._explicit_abstain_conf is None:
                            self.abstain_confidence = float(meta.get("abstain_confidence", self.abstain_confidence))
                        if self._explicit_max_entropy is None:
                            self.max_entropy = float(meta.get("max_entropy", self.max_entropy))
                        if isinstance(meta.get("state_labels"), list) and meta["state_labels"]:
                            self.state_labels = tuple(str(x) for x in meta["state_labels"])
                        if isinstance(meta.get("affordance_labels"), list) and meta["affordance_labels"]:
                            self.affordance_labels = tuple(str(x) for x in meta["affordance_labels"])
                        self.feature_dim = int(meta.get("feature_dim", SCENE_FEATURE_DIM))
                        self.model_version = str(meta.get("schema_version", "1.0"))
                except Exception as exc:
                    logger.debug("Router meta load warning: %s", exc)

                try:
                    import onnxruntime as ort

                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 1
                    opts.inter_op_num_threads = 1
                    opts.log_severity_level = 3
                    sess = ort.InferenceSession(
                        str(self.model_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self._input_name = sess.get_inputs()[0].name
                    self._session = sess
                    self._load_error = None
                    logger.info(
                        "Loaded ScreenStateRouter ONNX (%s, dim=%d, T=%.3f)",
                        self.model_path.name,
                        self.feature_dim,
                        self.temperature,
                    )
                except Exception as exc:
                    self._session = None
                    self._load_error = f"ort_load_failed: {exc}"
                    logger.warning("Failed to load ScreenStateRouter ONNX: %s", exc)
            finally:
                self._load_attempted = True

    def predict_features(self, features: np.ndarray) -> Optional[RouterPrediction]:
        self._ensure_loaded()
        if self._session is None:
            return None
        t0 = time.perf_counter()
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.feature_dim:
            return None
        outputs = self._session.run(None, {self._input_name: x})
        state_logits = np.asarray(outputs[0][0], dtype=np.float64)
        aff_logits = np.asarray(outputs[1][0], dtype=np.float64)

        state_probs = _softmax(state_logits, self.temperature)
        aff_probs = _softmax(aff_logits, 1.0)
        entropy = _norm_entropy(state_probs)

        order = np.argsort(state_probs)[::-1]
        top_idx = int(order[0])
        top_conf = float(state_probs[top_idx])
        raw_name = self.state_labels[top_idx] if top_idx < len(self.state_labels) else StateID.UNKNOWN.value
        raw_state = _parse_state_id(raw_name)

        abstained = (top_conf < self.abstain_confidence) or (entropy > self.max_entropy)
        final_state = StateID.UNKNOWN if abstained else raw_state

        aff_idx = int(np.argmax(aff_probs))
        aff_name = (
            self.affordance_labels[aff_idx]
            if aff_idx < len(self.affordance_labels)
            else "abstain_unknown"
        )
        aff_conf = float(aff_probs[aff_idx])
        if abstained and aff_conf < 0.55:
            aff_name = "abstain_unknown"

        top_cands: List[Tuple[str, float]] = []
        for idx in order[:4]:
            i = int(idx)
            label = self.state_labels[i] if i < len(self.state_labels) else StateID.UNKNOWN.value
            top_cands.append((label, float(state_probs[i])))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RouterPrediction(
            state_id=final_state,
            raw_top_state=raw_state,
            confidence=top_conf,
            entropy=entropy,
            affordance=aff_name,
            affordance_confidence=aff_conf,
            abstained=abstained,
            top_candidates=tuple(top_cands),
            latency_ms=latency_ms,
        )

    def predict(self, ctx: PerceptionContext, *, include_visual: bool = True) -> Optional[RouterPrediction]:
        self._ensure_loaded()
        if self._session is None or ctx is None:
            return None
        feats = extract_scene_features(ctx, include_visual=include_visual)
        return self.predict_features(feats)


_SINGLETON_LOCK = threading.Lock()
_SINGLETON_ROUTER: Optional[ScreenStateRouter] = None


def get_screen_state_router() -> ScreenStateRouter:
    global _SINGLETON_ROUTER
    if _SINGLETON_ROUTER is None:
        with _SINGLETON_LOCK:
            if _SINGLETON_ROUTER is None:
                _SINGLETON_ROUTER = ScreenStateRouter()
    return _SINGLETON_ROUTER


def reset_screen_state_router_singleton() -> None:
    global _SINGLETON_ROUTER
    with _SINGLETON_LOCK:
        _SINGLETON_ROUTER = None


__all__ = [
    "RouterPrediction",
    "ScreenStateRouter",
    "default_router_model_path",
    "get_screen_state_router",
    "reset_screen_state_router_singleton",
]
