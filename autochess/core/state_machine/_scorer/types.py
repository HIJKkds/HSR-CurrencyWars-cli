# -*- coding: utf-8 -*-
"""
core/state_machine/_scorer/types.py - 状态打分器数据类型、权重配置与公共特征计算辅助函数
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from core.state_machine.context import PerceptionContext

ALL_TARGET_CLASSES = [
    "slot_front",
    "slot_bench",
    "slot_shop",
    "slot_item",
    "num_gold",
    "num_pop",
    "btn_buy_exp",
    "btn_refresh",
    "btn_battle",
    "drop_mineral",
    "num_hp",
    "num_stage",
    "slot_partner",
    "btn_auto_battle",
    "slot_special_shop",
]


@dataclass
class FeatureWeightConfig:
    """特征权重配置"""

    w_yolo: float = 0.5
    w_ocr: float = 0.0
    w_layout: float = 0.5
    w_exclusion: float = 1.0
    enable_ocr: bool = False


@dataclass
class StateSignature:
    """状态特征签名定义"""

    required_classes: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    forbidden_classes: List[str] = field(default_factory=list)
    expected_card_count: int = 0
    card_class_name: str = ""
    min_refresh_buttons: Optional[int] = None
    max_refresh_buttons: Optional[int] = None
    keywords: list = field(default_factory=list)


class ScorerResult(float):
    """评分结果复合对象：既可当作 float 比较，亦支持解构成 (score, details)"""

    details: Dict[str, Any]

    def __new__(cls, value: float, details: Dict[str, Any]):
        obj = super().__new__(cls, float(value))
        obj.details = details
        return obj

    def __iter__(self):
        yield float(self)
        yield self.details

    def __getitem__(self, index: int) -> Any:
        if index == 0:
            return float(self)
        if index == 1:
            return self.details
        raise IndexError("ScorerResult index out of range")

    def get(self, key: str, default: Any = None) -> Any:
        return self.details.get(key, default)

    @classmethod
    def make(
        cls,
        confidence: float = 0.0,
        yolo_score: Optional[float] = None,
        ocr_score: float = 0.0,
        layout_score: Optional[float] = None,
        penalty: float = 0.0,
        eff_ocr_w: float = 0.0,
        best_keyword: str = "",
    ) -> "ScorerResult":
        """快速构造规范化的 ScorerResult 实例，消除样板字典冗余"""
        conf = round(float(confidence), 4)
        yolo = conf if yolo_score is None else round(float(yolo_score), 4)
        layout = conf if layout_score is None else round(float(layout_score), 4)
        return cls(
            conf,
            {
                "confidence": conf,
                "yolo_score": yolo,
                "ocr_score": round(float(ocr_score), 4),
                "layout_score": layout,
                "penalty": round(float(penalty), 4),
                "eff_ocr_w": round(float(eff_ocr_w), 4),
                "best_keyword": best_keyword,
            },
        )


def _count_detection_classes(detections: List[Dict[str, Any]]) -> Dict[str, int]:
    """统一统计检出列表中各个类别的目标数量"""
    counts: Dict[str, int] = {}
    for d in detections:
        c = d.get("class_name", "")
        if c:
            counts[c] = counts.get(c, 0) + 1
    return counts


def _extract_card_text(d: Dict[str, Any], ctx: Optional[PerceptionContext] = None) -> str:
    """提取卡牌中的 OCR 文本并去除所有空白符"""
    ocr_val = d.get("ocr")
    txt = ""
    if isinstance(ocr_val, dict):
        txt = ocr_val.get("raw_text") or ocr_val.get("text") or ""
    elif isinstance(ocr_val, str):
        txt = ocr_val
    if not txt:
        txt = d.get("text") or d.get("ocr_text") or ""
    if not txt and ctx is not None and hasattr(ctx, "get_text_in_box") and d.get("box"):
        try:
            txt = ctx.get_text_in_box(d.get("box", [])) or ""
        except Exception:
            txt = ""
    return "".join(str(txt).split())


def _compute_weighted_score(
    ctx: PerceptionContext,
    extra: Dict[str, Any],
    weights: Optional[FeatureWeightConfig],
    w_cfg: FeatureWeightConfig,
    base_conf: float,
    has_valid_shop: bool,
    *,
    layout_factor: Optional[float] = None,
    ocr_factor: Optional[float] = None,
    keyword: str = "",
    soft_exclusions: int = 0,
) -> ScorerResult:
    """模块级加权评分构造器，避免在 evaluate_state 热路径重复创建闭包"""
    w_excl = float(getattr(w_cfg, "w_exclusion", 1.0))
    excl_pen = max(0.0, w_excl * min(1.0, soft_exclusions * 0.5)) if soft_exclusions > 0 else 0.0
    layout_s = float(base_conf if layout_factor is None else layout_factor)

    w_y = float(getattr(w_cfg, "w_yolo", 0.5))
    w_l = float(getattr(w_cfg, "w_layout", 0.5))
    raw_w_o = float(getattr(w_cfg, "w_ocr", 0.0))
    eff_o = raw_w_o if (getattr(w_cfg, "enable_ocr", False) or raw_w_o > 0.0) else 0.0

    is_default_weights = (
        weights is None
        or (abs(w_y - 0.5) <= 1e-6 and abs(w_l - 0.5) <= 1e-6 and eff_o <= 1e-6)
    )

    if ocr_factor is not None:
        ocr_s = max(0.0, min(1.0, float(ocr_factor)))
    elif has_valid_shop:
        ocr_s = 1.0
    elif is_default_weights:
        ocr_s = 0.0
    else:
        has_any_ocr = extra.get("_cached_has_any_ocr")
        if has_any_ocr is None:
            has_any_ocr = any(_extract_card_text(d, ctx) for d in ctx.detections)
            extra["_cached_has_any_ocr"] = has_any_ocr
        ocr_s = 1.0 if has_any_ocr else 0.0

    if is_default_weights:
        adj_conf = max(0.0, min(1.0, base_conf - excl_pen))
        return ScorerResult.make(
            adj_conf,
            yolo_score=base_conf,
            ocr_score=ocr_s,
            layout_score=layout_s,
            penalty=excl_pen,
            eff_ocr_w=0.0,
            best_keyword=keyword,
        )

    mean_det_conf = extra.get("_cached_mean_det_conf")
    if mean_det_conf is None:
        conf_sum = 0.0
        conf_cnt = 0
        for d in ctx.detections:
            c_raw = d.get("conf", d.get("confidence"))
            if c_raw is not None:
                c_val = float(c_raw)
                conf_sum += 0.0 if c_val < 0.0 else (1.0 if c_val > 1.0 else c_val)
                conf_cnt += 1
        mean_det_conf = (conf_sum / conf_cnt) if conf_cnt > 0 else -1.0
        extra["_cached_mean_det_conf"] = mean_det_conf

    if mean_det_conf >= 0.0:
        yolo_s = max(0.0, min(1.0, 0.5 * base_conf + 0.5 * max(base_conf * 0.85, mean_det_conf)))
    else:
        yolo_s = float(base_conf)

    total_w = w_y + w_l + eff_o
    if total_w > 1e-6:
        conf = (w_y * yolo_s + w_l * layout_s + eff_o * ocr_s) / total_w
    else:
        conf = base_conf
    conf = max(0.0, min(1.0, conf - excl_pen))
    return ScorerResult.make(
        conf,
        yolo_score=yolo_s,
        ocr_score=ocr_s,
        layout_score=layout_s,
        penalty=excl_pen,
        eff_ocr_w=eff_o,
        best_keyword=keyword,
    )


def _get_cached_all_texts(ctx: PerceptionContext, extra: Dict[str, Any]) -> str:
    """缓存整帧拼接 OCR 文本，供 DIALOGUE 与 PROTAGONIST_SELECT 共用"""
    cached = extra.get("_cached_all_texts")
    if cached is not None:
        return cached
    all_texts = " ".join(_extract_card_text(d, ctx) for d in ctx.detections)
    ocr_results = getattr(ctx, "ocr_results", None)
    if isinstance(ocr_results, list) and ocr_results:
        all_texts += " " + " ".join(str(r.get("text", "")) for r in ocr_results if isinstance(r, dict))
    extra["_cached_all_texts"] = all_texts
    return all_texts


def is_boss_preview_card(
    det: Dict[str, Any],
    screen_w: float = 1920.0,
    screen_h: float = 1080.0,
) -> bool:
    """判定检测框是否为位面首领高瘦预览卡框（bossck 334x783 实机几何与标签特征）。"""
    if not isinstance(det, dict):
        return False

    raw_label = str(det.get("raw_label") or det.get("label") or "").strip().lower()
    if raw_label == "bossck":
        return True

    if str(det.get("class_name") or "").strip().lower() == "bossck":
        return True

    m = det.get("match")
    if isinstance(m, dict):
        for k in ("name", "canonical_name", "friendly_name"):
            if str(m.get(k) or "").strip().lower() == "bossck":
                return True

    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            bw = float(box[2]) - float(box[0])
            bh = float(box[3]) - float(box[1])
            sh = float(screen_h) if screen_h and float(screen_h) > 0 else 1080.0
            if bw > 0 and bh > 0:
                aspect = bh / bw
                rel_h = bh / sh
                if 1.90 <= aspect <= 2.85 and 0.46 <= rel_h <= 0.88:
                    return True
        except (TypeError, ValueError):
            pass

    return False


def is_large_left_partner(
    det: Dict[str, Any],
    screen_w: float = 1920.0,
    screen_h: float = 1080.0,
) -> bool:
    """判定检测框是否为幕间茶歇左侧大比例奇遇伙伴立绘/图样 (slot_partner)。"""
    if not isinstance(det, dict):
        return False
    if str(det.get("class_name") or "").strip() != "slot_partner":
        return False

    sw = float(screen_w) if screen_w and float(screen_w) > 0 else 1920.0
    sh = float(screen_h) if screen_h and float(screen_h) > 0 else 1080.0

    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw = x2 - x1
            bh = y2 - y1
            cx = (x1 + x2) * 0.5
            if bw > 0 and bh > 0 and cx <= sw * 0.55:
                if (bw / sw) >= 0.15 or (bh / sh) >= 0.25:
                    return True
        except (TypeError, ValueError):
            pass

    return False


__all__ = [
    "ALL_TARGET_CLASSES",
    "FeatureWeightConfig",
    "StateSignature",
    "ScorerResult",
    "_count_detection_classes",
    "_extract_card_text",
    "_compute_weighted_score",
    "_get_cached_all_texts",
    "is_boss_preview_card",
    "is_large_left_partner",
]
