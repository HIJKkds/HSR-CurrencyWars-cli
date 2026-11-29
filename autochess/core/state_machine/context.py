# -*- coding: utf-8 -*-
"""
core/state_machine/context.py - 视觉感知与上下文数据载体
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.settings import GLOBAL_SETTINGS


@dataclass
class PerceptionContext:
    """单帧全要素感知上下文载体"""
    frame: Optional[np.ndarray] = None
    resolution: Tuple[int, int] = (1920, 1080)
    detections: List[Dict[str, Any]] = field(default_factory=list)
    ocr_tokens: List[Dict[str, Any]] = field(default_factory=list)
    all_ocr_text: str = ""
    timestamp: float = field(default_factory=time.time)
    extra_info: Dict[str, Any] = field(default_factory=dict)
    is_stable: bool = True
    _cached_unique_cards: Dict[Tuple[str, float, float], List[Dict[str, Any]]] = field(
        default_factory=dict, repr=False
    )

    @classmethod
    def from_recognizer_report(
        cls, frame: Optional[np.ndarray], report: Dict[str, Any]
    ) -> PerceptionContext:
        """从 LiveGameRecognizer 识别报告构造感知上下文"""
        res_raw = report.get("resolution", (1920, 1080))
        if isinstance(res_raw, dict):
            resolution = (int(res_raw.get("width", 1920)), int(res_raw.get("height", 1080)))
        elif isinstance(res_raw, (list, tuple)) and len(res_raw) >= 2:
            resolution = (int(res_raw[0]), int(res_raw[1]))
        else:
            resolution = (1920, 1080)

        detections = report.get("detections", [])
        raw_ocr_results = report.get("ocr_results", [])
        extra_info = report.get("extra_info", {})

        ocr_tokens = list(report.get("ocr_tokens", []))
        if not ocr_tokens:
            for item in raw_ocr_results:
                if isinstance(item, dict) and "text" in item:
                    ocr_tokens.append(item)
            for d in detections:
                ocr_val = d.get("ocr")
                d_box = d.get("box", [0, 0, 0, 0])
                if isinstance(ocr_val, dict):
                    for st in ocr_val.get("tokens") or []:
                        st_text = st.get("text", "").strip()
                        if st_text:
                            st_box = st.get("box", [0, 0, 0, 0])
                            glob_box = [
                                d_box[0] + st_box[0],
                                d_box[1] + st_box[1],
                                d_box[0] + st_box[2],
                                d_box[1] + st_box[3],
                            ]
                            ocr_tokens.append({"text": st_text, "box": glob_box, "center": st.get("center", (0, 0))})
                elif isinstance(ocr_val, str) and ocr_val.strip():
                    ocr_tokens.append({"text": ocr_val.strip(), "box": d_box, "center": d.get("center", (0, 0))})

        all_text = report.get("all_ocr_text", "")
        if not all_text:
            texts = [str(r.get("text", "")).strip() for r in ocr_tokens if r.get("text")]
            all_text = " ".join(texts)

        return cls(
            frame=frame,
            resolution=resolution,
            detections=detections,
            ocr_tokens=ocr_tokens,
            all_ocr_text=all_text,
            extra_info=extra_info,
            is_stable=bool(report.get("is_stable", True)),
        )

    @property
    def gold(self) -> Optional[int]:
        if "gold" in self.extra_info and self.extra_info["gold"] is not None:
            return int(self.extra_info["gold"])
        for d in self.detections:
            if d.get("class_name") == "num_gold" and d.get("extracted_value") is not None:
                return int(d["extracted_value"])
        return None

    @property
    def current_pop(self) -> Optional[int]:
        if "current_pop" in self.extra_info and self.extra_info["current_pop"] is not None:
            return int(self.extra_info["current_pop"])
        pop_tuple = self.population
        return pop_tuple[0] if pop_tuple and pop_tuple[0] is not None else None

    @property
    def max_pop(self) -> Optional[int]:
        if "max_pop" in self.extra_info and self.extra_info["max_pop"] is not None:
            return int(self.extra_info["max_pop"])
        pop_tuple = self.population
        return pop_tuple[1] if pop_tuple and pop_tuple[1] is not None else None

    @property
    def population(self) -> Optional[Tuple[Optional[int], Optional[int]]]:
        if "population" in self.extra_info and self.extra_info["population"] is not None:
            p = self.extra_info["population"]
            if isinstance(p, (tuple, list)) and len(p) >= 2:
                return (p[0], p[1])
        for d in self.detections:
            if d.get("class_name") == "num_pop" and "population" in d:
                p = d["population"]
                if isinstance(p, (tuple, list)) and len(p) >= 2:
                    return (p[0], p[1])
        return None

    def get_detections(self, class_name: Optional[str] = None) -> List[Dict[str, Any]]:
        if class_name is None:
            return list(self.detections)
        return [d for d in self.detections if d.get("class_name") == class_name]

    def count_class(self, class_name: str) -> int:
        return sum(1 for d in self.detections if d.get("class_name") == class_name)

    def get_non_empty_slots(
        self, class_names: Optional[Sequence[str]] = None
    ) -> List[Dict[str, Any]]:
        target_classes = set(class_names) if class_names else {"slot_front", "slot_bench", "slot_shop", "slot_item"}
        return [
            d for d in self.detections
            if d.get("class_name") in target_classes and not d.get("is_empty", False)
        ]

    def get_unique_cards(
        self,
        class_name: str = "slot_shop",
        iou_x_thresh: Optional[float] = None,
        iou_y_thresh: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """按 2D 空间重叠度去重获取唯一卡牌列表，保护上下两排卡牌布局（阈值默认读 settings）"""
        iou_x = (
            float(iou_x_thresh)
            if iou_x_thresh is not None
            else float(GLOBAL_SETTINGS.shop.card_dedup_iou_x)
        )
        iou_y = (
            float(iou_y_thresh)
            if iou_y_thresh is not None
            else float(GLOBAL_SETTINGS.shop.card_dedup_iou_y)
        )
        cache_key = (class_name, float(iou_x), float(iou_y))
        if cache_key in self._cached_unique_cards:
            return self._cached_unique_cards[cache_key]

        candidates = [d for d in self.detections if d.get("class_name") == class_name]
        if not candidates:
            self._cached_unique_cards[cache_key] = []
            return []

        candidates.sort(key=lambda d: (d.get("box", [0, 0, 0, 0])[1], d.get("box", [0, 0, 0, 0])[0]))
        unique: List[Dict[str, Any]] = []

        for cand in candidates:
            c_box = cand.get("box", [0, 0, 0, 0])
            c_x1, c_y1, c_x2, c_y2 = float(c_box[0]), float(c_box[1]), float(c_box[2]), float(c_box[3])
            c_w, c_h = max(1.0, c_x2 - c_x1), max(1.0, c_y2 - c_y1)

            merged = False
            for idx, existing in enumerate(unique):
                e_box = existing.get("box", [0, 0, 0, 0])
                e_x1, e_y1, e_x2, e_y2 = float(e_box[0]), float(e_box[1]), float(e_box[2]), float(e_box[3])
                e_w, e_h = max(1.0, e_x2 - e_x1), max(1.0, e_y2 - e_y1)

                inter_x = max(0.0, min(c_x2, e_x2) - max(c_x1, e_x1))
                inter_y = max(0.0, min(c_y2, e_y2) - max(c_y1, e_y1))
                if (inter_x / min(c_w, e_w) >= iou_x) and (inter_y / min(c_h, e_h) >= iou_y):
                    if float(cand.get("conf", 0.0)) > float(existing.get("conf", 0.0)):
                        unique[idx] = cand
                    merged = True
                    break

            if not merged:
                unique.append(cand)

        unique.sort(key=lambda d: d.get("box", [0, 0, 0, 0])[0])
        self._cached_unique_cards[cache_key] = unique
        return unique

    def get_tokens_in_box(self, box: Sequence[float]) -> List[Dict[str, Any]]:
        if not box or len(box) < 4:
            return []
        bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        matched_tokens: List[Dict[str, Any]] = []

        for t in self.ocr_tokens:
            cx, cy = None, None
            c = t.get("center")
            b = t.get("box")
            if c and isinstance(c, (list, tuple)) and len(c) >= 2:
                cx, cy = float(c[0]), float(c[1])
            elif b and isinstance(b, (list, tuple)) and len(b) >= 4:
                cx = (float(b[0]) + float(b[2])) / 2.0
                cy = (float(b[1]) + float(b[3])) / 2.0

            if cx is not None and cy is not None:
                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                    matched_tokens.append(t)
            elif b and isinstance(b, (list, tuple)) and len(b) >= 4:
                if float(b[0]) >= bx1 and float(b[1]) >= by1 and float(b[2]) <= bx2 and float(b[3]) <= by2:
                    matched_tokens.append(t)

        return matched_tokens

    def get_text_in_box(self, box: Sequence[float]) -> str:
        tokens = self.get_tokens_in_box(box)
        texts = [str(t.get("text", "")).strip() for t in tokens if t.get("text")]
        return " ".join(texts)


__all__ = ["PerceptionContext"]
