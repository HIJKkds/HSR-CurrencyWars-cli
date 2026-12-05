from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from core.settings import GLOBAL_SETTINGS
def _xyxy(box: Any) -> Tuple[float, float, float, float]: b = box if isinstance(box, (list, tuple, np.ndarray)) and len(box) >= 4 else (0, 0, 0, 0); return float(b[0]), float(b[1]), float(b[2]), float(b[3])
@dataclass
class PerceptionContext:
    frame: Optional[np.ndarray] = None; resolution: Tuple[int, int] = (1920, 1080)
    detections: List[Dict[str, Any]] = field(default_factory = list); ocr_tokens: List[Dict[str, Any]] = field(default_factory = list)
    all_ocr_text: str = ""; timestamp: float = field(default_factory = time.time)
    extra_info: Dict[str, Any] = field(default_factory = dict); is_stable: bool = True
    _cached_unique_cards: Dict[Tuple[str, float, float], List[Dict[str, Any]]] = field(default_factory = dict, repr = False)
    @classmethod
    def from_recognizer_report(cls, frame: Optional[np.ndarray], report: Dict[str, Any]) -> PerceptionContext:
        res_raw = report.get("resolution", (1920, 1080))
        if isinstance(res_raw, dict): resolution = (int(res_raw.get("width", 1920)), int(res_raw.get("height", 1080)))
        elif isinstance(res_raw, (list, tuple)) and len(res_raw) >= 2: resolution = (int(res_raw[0]), int(res_raw[1]))
        else: resolution = (1920, 1080)
        detections = report.get("detections", []); ocr_tokens = list(report.get("ocr_tokens", []))
        if not ocr_tokens:
            for item in report.get("ocr_results", []):
                if isinstance(item, dict) and "text" in item: ocr_tokens.append(item)
            for d in detections:
                ocr_val, d_box = d.get("ocr"), d.get("box", [0, 0, 0, 0])
                if isinstance(ocr_val, dict):
                    for st in ocr_val.get("tokens") or []:
                        st_text = st.get("text", "").strip()
                        if not st_text: continue
                        st_box = st.get("box", [0, 0, 0, 0]); full_box = [d_box[0] + st_box[0], d_box[1] + st_box[1], d_box[0] + st_box[2], d_box[1] + st_box[3]]; ocr_tokens.append({"text": st_text, "box": full_box, "center": ((full_box[0] + full_box[2]) / 2.0, (full_box[1] + full_box[3]) / 2.0),})
                elif isinstance(ocr_val, str) and ocr_val.strip(): ocr_tokens.append({"text": ocr_val.strip(), "box": d_box, "center": d.get("center", (0, 0))})
        all_text = report.get("all_ocr_text", "")
        if not all_text: all_text = " ".join(str(r.get("text", "")).strip() for r in ocr_tokens if r.get("text"))
        return cls(frame = frame, resolution = resolution, detections = detections, ocr_tokens = ocr_tokens, all_ocr_text = all_text, extra_info = report.get("extra_info", {}), is_stable = bool(report.get("is_stable", True)),)
    @property
    def gold(self) -> Optional[int]:
        if self.extra_info.get("gold") is not None: return int(self.extra_info["gold"])
        for d in self.detections:
            if d.get("class_name") == "num_gold" and d.get("extracted_value") is not None: return int(d["extracted_value"])
        return None
    @property
    def current_pop(self) -> Optional[int]:
        if self.extra_info.get("current_pop") is not None: return int(self.extra_info["current_pop"])
        pop = self.population; return pop[0] if pop and pop[0] is not None else None
    @property
    def max_pop(self) -> Optional[int]:
        if self.extra_info.get("max_pop") is not None: return int(self.extra_info["max_pop"])
        pop = self.population; return pop[1] if pop and pop[1] is not None else None
    @property
    def population(self) -> Optional[Tuple[Optional[int], Optional[int]]]:
        sources = [self.extra_info.get("population")]; sources += [d.get("population") for d in self.detections if d.get("class_name") == "num_pop"]
        for p in sources:
            if isinstance(p, (tuple, list)) and len(p) >= 2: return (p[0], p[1])
        return None
    def get_detections(self, class_name: Optional[str] = None) -> List[Dict[str, Any]]:
        if class_name is None: return list(self.detections)
        return [d for d in self.detections if d.get("class_name") == class_name]
    def count_class(self, class_name: str) -> int: return sum(1 for d in self.detections if d.get("class_name") == class_name)
    def get_non_empty_slots(self, class_names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]: target = set(class_names) if class_names else {"slot_front", "slot_bench", "slot_shop", "slot_item"}; return [d for d in self.detections if d.get("class_name") in target and not d.get("is_empty", False)]
    def get_unique_cards(self, class_name: str = "slot_shop", iou_x_thresh: Optional[float] = None, iou_y_thresh: Optional[float] = None,) -> List[Dict[str, Any]]:
        iou_x = float(GLOBAL_SETTINGS.shop.card_dedup_iou_x if iou_x_thresh is None else iou_x_thresh); iou_y = float(GLOBAL_SETTINGS.shop.card_dedup_iou_y if iou_y_thresh is None else iou_y_thresh)
        cache_key = (class_name, iou_x, iou_y)
        if cache_key in self._cached_unique_cards: return self._cached_unique_cards[cache_key]
        candidates = [d for d in self.detections if d.get("class_name") == class_name]
        if not candidates: self._cached_unique_cards[cache_key] = []; return []
        candidates.sort(key = lambda d: (_xyxy(d.get("box"))[1], _xyxy(d.get("box"))[0]))
        unique: List[Dict[str, Any]] = []
        for cand in candidates:
            c_x1, c_y1, c_x2, c_y2 = _xyxy(cand.get("box")); c_w, c_h = max(1.0, c_x2 - c_x1), max(1.0, c_y2 - c_y1)
            merged = False
            for idx, existing in enumerate(unique):
                e_x1, e_y1, e_x2, e_y2 = _xyxy(existing.get("box")); e_w, e_h = max(1.0, e_x2 - e_x1), max(1.0, e_y2 - e_y1)
                inter_x = max(0.0, min(c_x2, e_x2) - max(c_x1, e_x1)); inter_y = max(0.0, min(c_y2, e_y2) - max(c_y1, e_y1))
                if (inter_x / min(c_w, e_w) >= iou_x) and (inter_y / min(c_h, e_h) >= iou_y):
                    if float(cand.get("conf", 0.0)) > float(existing.get("conf", 0.0)): unique[idx] = cand
                    merged = True; break
            if not merged: unique.append(cand)
        unique.sort(key = lambda d: _xyxy(d.get("box"))[0]); self._cached_unique_cards[cache_key] = unique
        return unique
    def get_tokens_in_box(self, box: Sequence[float]) -> List[Dict[str, Any]]:
        if not box or len(box) < 4: return []
        bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3]); matched: List[Dict[str, Any]] = []
        for t in self.ocr_tokens:
            c, b = t.get("center"), t.get("box"); cx = cy = None
            if c and isinstance(c, (list, tuple)) and len(c) >= 2: cx, cy = float(c[0]), float(c[1])
            elif b and isinstance(b, (list, tuple)) and len(b) >= 4: cx, cy = (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0
            if cx is not None and cy is not None:
                if bx1 <= cx <= bx2 and by1 <= cy <= by2: matched.append(t)
            elif b and isinstance(b, (list, tuple)) and len(b) >= 4:
                if float(b[0]) >= bx1 and float(b[1]) >= by1 and float(b[2]) <= bx2 and float(b[3]) <= by2: matched.append(t)
        return matched
    def get_text_in_box(self, box: Sequence[float]) -> str: texts = [str(t.get("text", "")).strip() for t in self.get_tokens_in_box(box) if t.get("text")]; return " ".join(texts)
__all__ = ["PerceptionContext"]
