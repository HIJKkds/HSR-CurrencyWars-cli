# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/card_structural_priors.py - L1 卡牌结构先验（站位图标 / 费用色条 / 动态角标掩码）

本模块只依赖 opencv + numpy，纯 CPU，全部按「相对比例」计算，天然兼容 1080p / 2K / 4K。

三类结构先验：

1. ``detect_position_badge(crop)`` —— 右上角黑底双格站位图标：
   - 上格 = 前排槽位，下格 = 后排槽位；实心（白/红实块）= 该行可用，空心描边 = 该行不可用；
   - 上实下空 => 前排，上空下实 => 后排，双实 => 前后排；
   - 未检出黑底双格图标（被遮挡 / 模板缺角标，例如 gallery 的 zgn.png）时返回 ``(None, 0.0)``，
     绝不强行给出站位结论，避免把「未检出」当成过滤依据。

2. ``detect_cost_tier_bar(crop)`` —— 卡牌底部费用色带（1费灰 / 2费绿 / 3费蓝 / 4费紫 / 5费金）：
   - 在底部相对区间定位「行内色相高度一致」的色带行，再按 HSV 判级；
   - 置信度不足（遮挡、战斗特效染色、卡框外露）时返回 ``(None, 低置信度)``，调用方平滑退化。

3. ``mask_dynamic_overlays(crop, category)`` —— 高频动态角标温和屏蔽：
   - ``recommend``（左上角推荐大拇指）与 ``badge``（右上角站位框）都只是可选增强，默认全关（恒等映射）；
   - 实测「只掩 recommend」会让 shot_0020 的 5 个真实 bench 槽位中 3 个相似度下降（最多 -0.10），
     说明未重训的 DINOv2 模板对齐会被掩码破坏，必须由调用方同步掩码模板后再开启。

此外提供 61 角色的 ``(cost, position)`` 结构映射表与候选重排惩罚系数，
把 ``zgnqg(2费·前后排)`` 与 ``kldl(1费·后排)`` / ``bl(2费·后排)`` 这类同色系误认从数学上分开。
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger("LiveGameRecognizer")

# ---------------------------------------------------------------------------
# 站位语义常量（与 data/characters.json 的 position 字段严格一致）
# ---------------------------------------------------------------------------
POSITION_FRONT = "前排"
POSITION_BACK = "后排"
POSITION_BOTH = "前后排"

KNOWN_POSITIONS: Tuple[str, ...] = (POSITION_FRONT, POSITION_BACK, POSITION_BOTH)

COST_TIER_NAMES: Dict[int, str] = {1: "1费灰", 2: "2费绿", 3: "3费蓝", 4: "4费紫", 5: "5费金"}

# OpenCV HSV 色相（0~179）实测中位值（324 张 gallery 模板标定）：
# 2费 H≈87(S≈169) / 3费 H≈115(S≈155) / 4费 H≈128(S≈143) / 5费 H≈19(S≈150) / 1费 S≈33（灰）
_COST_HUE_CENTERS: Dict[int, float] = {2: 87.0, 3: 115.0, 4: 128.0, 5: 19.0}
_COST_HUE_SIGMA = 6.0
_GREY_MAX_SAT = 62.0

# 站位图标前景/黑底判据：黑底实测 V≈6~14、卡框暗边 V≈30~45
_DARK_V = 68.0
_DARK_S = 130.0
_BRIGHT_V = 118.0

# 双格配对评分接受阈值（62 张真实 gallery 模板标定：正确样本最低 0.73，错误样本最高 0.60）
_PAIR_ACCEPT_SCORE = 0.70


def _as_bgr(crop: Any) -> Optional[np.ndarray]:
    """校验并返回 uint8 BGR 图像；非法输入返回 None。"""
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        return None
    arr = crop
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    if arr.shape[2] == 3:
        return arr if arr.dtype == np.uint8 else arr.astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def is_blank_slot_crop(crop: Any, *, std_thresh: float = 14.0, edge_thresh: float = 0.06) -> bool:
    """判定裁切是否为「空槽 / 占位符」（近乎纯色）——此时任何结构先验都不可信。

    实测 1080p 空槽 std 约 1.8~3.7、边缘密度 <0.03，而真实卡牌 std>60、边缘密度 >0.23。
    """
    bgr = _as_bgr(crop)
    if bgr is None:
        return True
    h, w = bgr.shape[:2]
    if h < 16 or w < 16:
        return True
    inner = bgr[int(h * 0.12) : int(h * 0.88), int(w * 0.12) : int(w * 0.88)]
    if inner.size < 64:
        return True
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) >= std_thresh:
        return False
    edges = cv2.Canny(gray, 40, 110)
    return float(edges.mean() / 255.0) < edge_thresh


# ---------------------------------------------------------------------------
# 1. 右上角站位图标
# ---------------------------------------------------------------------------
def _glyph_candidates(roi: np.ndarray) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """提取右上象限内「疑似角标格子」的亮色实心/环形连通域。"""
    rh, rw = roi.shape[:2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0].astype(np.int32)
    ss = hsv[:, :, 1].astype(np.int32)
    vv = hsv[:, :, 2].astype(np.int32)
    dark = (vv < _DARK_V) & (ss < _DARK_S)
    bright = vv >= _BRIGHT_V
    # 站位「该行可用」也可能用红色实块表示（实测 2K 前排占用位为红色实心格），一并作为前景
    red = ((hh <= 13) | (hh >= 167)) & (ss >= 105) & (vv >= 105)
    fg = (bright | red).astype(np.uint8)
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(fg, 8)
    roi_area = float(max(1, rh * rw))
    out: List[Dict[str, Any]] = []
    for i in range(1, n):
        gx, gy, gw, gh, area = (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4]))
        if area < max(6, roi_area * 0.0025) or area > roi_area * 0.09:
            continue
        if gw < 4 or gh < 4:
            continue
        aspect = gw / float(max(1, gh))
        if aspect < 0.5 or aspect > 2.0:
            continue
        mask = lbl[gy : gy + gh, gx : gx + gw] == i
        cx0, cx1 = max(0, int(gw * 0.30)), max(1, int(gw * 0.70))
        cy0, cy1 = max(0, int(gh * 0.30)), max(1, int(gh * 0.70))
        center_ratio = float(mask[cy0:cy1, cx0:cx1].mean()) if mask.size else 0.0
        fill_ratio = float(mask.mean()) if mask.size else 0.0
        # 外环黑底占比（角标格子必须嵌在近黑底图标里）
        pad = max(2, int(round(max(gw, gh) * 0.22)))
        ex0, ey0 = max(0, gx - pad), max(0, gy - pad)
        ex1, ey1 = min(rw, gx + gw + pad), min(rh, gy + gh + pad)
        region_dark = dark[ey0:ey1, ex0:ex1]
        glyph_mask = lbl[ey0:ey1, ex0:ex1] == i
        surround = region_dark & (~glyph_mask)
        surround_dark = float(surround.mean()) if surround.size else 0.0
        out.append({
            "x": gx,
            "y": gy,
            "w": gw,
            "h": gh,
            "area": area,
            "cx": float(cents[i][0]),
            "cy": float(cents[i][1]),
            "center_ratio": center_ratio,
            "fill_ratio": fill_ratio,
            "surround_dark": surround_dark,
            "filled": bool(center_ratio >= 0.55 and fill_ratio >= 0.45),
        })
    return out, dark


def _score_glyph_pair(u: Dict[str, Any], v: Dict[str, Any], dark: np.ndarray, roi_w: float) -> Optional[Dict[str, Any]]:
    """对纵向相邻的两格打分；不满足硬几何条件返回 None。"""
    if v["cy"] <= u["cy"]:
        return None
    wmax = float(max(u["w"], v["w"], 1))
    hmax = float(max(u["h"], v["h"], 1))
    size_sim = 0.5 * (min(u["w"], v["w"]) / wmax) + 0.5 * (min(u["h"], v["h"]) / hmax)
    if size_sim < 0.60:
        return None
    dy = v["cy"] - u["cy"]
    ratio = dy / hmax
    spacing = 1.0 if 1.0 <= ratio <= 2.4 else max(0.0, 1.0 - abs(ratio - 1.7) / 1.4)
    dx = abs(u["cx"] - v["cx"]) / wmax
    align = max(0.0, 1.0 - dx * 2.2)
    if align < 0.35:
        return None
    gy0 = int(u["y"] + u["h"])
    gy1 = int(v["y"])
    gx0 = int(max(u["x"], v["x"]))
    gx1 = int(min(u["x"] + u["w"], v["x"] + v["w"]))
    if gy1 - gy0 >= 1 and gx1 - gx0 >= 1:
        gap_dark = float(dark[gy0:gy1, gx0:gx1].mean())
    else:
        gap_dark = 0.55
    surround_dark = min(u["surround_dark"], v["surround_dark"])
    rightness = min(1.0, max(0.0, (u["cx"] + v["cx"]) * 0.5 / max(1.0, roi_w)))
    score = (
        0.26 * size_sim
        + 0.24 * spacing
        + 0.18 * align
        + 0.16 * gap_dark
        + 0.10 * min(1.0, surround_dark * 2.0)
        + 0.06 * rightness
    )
    return {
        "score": float(score),
        "size_sim": float(size_sim),
        "spacing": float(spacing),
        "align": float(align),
        "gap_dark": float(gap_dark),
        "surround_dark": float(surround_dark),
        "top": u,
        "bottom": v,
    }


def analyze_position_badge(crop: Any) -> Dict[str, Any]:
    """站位图标完整诊断输出（供单测 / 日志排查）。"""
    out: Dict[str, Any] = {
        "position": None,
        "confidence": 0.0,
        "top_state": "absent",
        "bottom_state": "absent",
        "pair_score": 0.0,
        "reason": "",
        "search_roi": None,
    }
    bgr = _as_bgr(crop)
    if bgr is None:
        out["reason"] = "invalid_crop"
        return out
    h, w = bgr.shape[:2]
    if h < 24 or w < 24:
        out["reason"] = "crop_too_small"
        return out
    if is_blank_slot_crop(bgr):
        out["reason"] = "blank_slot"
        return out
    x0 = int(round(w * 0.46))
    y1 = max(14, int(round(h * 0.50)))
    roi = bgr[0:min(y1, h), x0:w]
    if roi.size == 0:
        out["reason"] = "empty_roi"
        return out
    out["search_roi"] = (x0, 0, roi.shape[1], roi.shape[0])
    glyphs, dark = _glyph_candidates(roi)
    if len(glyphs) < 2:
        out["reason"] = "badge_not_found"
        return out
    roi_w = float(roi.shape[1])
    best: Optional[Dict[str, Any]] = None
    for i in range(len(glyphs)):
        for j in range(i + 1, len(glyphs)):
            g1, g2 = glyphs[i], glyphs[j]
            u, v = (g1, g2) if g1["cy"] <= g2["cy"] else (g2, g1)
            scored = _score_glyph_pair(u, v, dark, roi_w)
            if scored is None:
                continue
            if best is None or scored["score"] > best["score"]:
                best = scored
    if best is None:
        out["reason"] = "badge_pair_rejected"
        return out
    top = best["top"]
    bottom = best["bottom"]
    out["top_state"] = "filled" if top["filled"] else "hollow"
    out["bottom_state"] = "filled" if bottom["filled"] else "hollow"
    out["pair_score"] = round(best["score"], 4)
    top_avail = bool(top["filled"])
    bottom_avail = bool(bottom["filled"])
    if not top_avail and not bottom_avail:
        out["reason"] = "both_unavailable"
        out["confidence"] = round(_clamp01(best["score"] * 0.45), 4)
        return out
    if best["score"] < _PAIR_ACCEPT_SCORE:
        out["reason"] = "low_pair_score"
        out["confidence"] = round(_clamp01(best["score"] * 0.45), 4)
        return out
    if top_avail and bottom_avail:
        out["position"] = POSITION_BOTH
    elif top_avail:
        out["position"] = POSITION_FRONT
    else:
        out["position"] = POSITION_BACK
    clarity = min(1.0, min(abs(top["center_ratio"] - 0.5), abs(bottom["center_ratio"] - 0.5)) * 3.0)
    conf = 0.48 + 0.20 * best["surround_dark"] + 0.16 * best["gap_dark"] + 0.16 * clarity
    conf += max(0.0, best["score"] - _PAIR_ACCEPT_SCORE) * 0.8
    out["confidence"] = round(_clamp01(conf), 4)
    return out


def detect_position_badge(crop: Any) -> Tuple[Optional[str], float]:
    """识别卡牌右上角站位图标 -> (``前排`` / ``后排`` / ``前后排`` 或 None, 置信度)。

    未检出黑底双格图标 / 被遮挡 / 双格皆不可用 => ``(None, 置信度<=0.30)``，绝不强行误滤。
    """
    info = analyze_position_badge(crop)
    pos = info.get("position")
    conf = float(info.get("confidence") or 0.0)
    if pos not in KNOWN_POSITIONS:
        return None, min(conf, 0.30)
    return str(pos), conf

# ---------------------------------------------------------------------------
# 2. 底部费用色带
# ---------------------------------------------------------------------------
def _row_color_stats(hsv_row: np.ndarray) -> Tuple[float, float, float, float]:
    """返回一行 HSV 的 (圆均值色相, 中位饱和度, 中位明度, 色相一致度 R)。"""
    hue = hsv_row[:, 0].astype(np.float32)
    sat = hsv_row[:, 1].astype(np.float32)
    val = hsv_row[:, 2].astype(np.float32)
    ang = hue * (np.pi / 90.0)
    wgt = np.maximum(sat, 1.0)
    cs = float(np.sum(np.cos(ang) * wgt) / np.sum(wgt))
    sn = float(np.sum(np.sin(ang) * wgt) / np.sum(wgt))
    resultant = float(np.hypot(cs, sn))
    mean_hue = float((np.degrees(np.arctan2(sn, cs)) * 0.5) % 180.0)
    return mean_hue, float(np.median(sat)), float(np.median(val)), resultant


def _classify_cost_color(hue: float, sat: float, val: float) -> Tuple[Optional[int], float]:
    """按 (H,S,V) 判定费用档位与置信度。"""
    if val < 45.0:
        return None, 0.0
    if sat < _GREY_MAX_SAT:
        # 灰色带：实测 1费 S 约 32~34，彩色档 S>=100
        conf = _clamp01(0.55 + (_GREY_MAX_SAT - sat) / 90.0)
        return 1, conf
    best_cost: Optional[int] = None
    best_score = 0.0
    for cost, center in _COST_HUE_CENTERS.items():
        delta = abs(hue - center)
        if delta > 90.0:
            delta = 180.0 - delta
        score = float(np.exp(-0.5 * (delta / _COST_HUE_SIGMA) ** 2))
        if score > best_score:
            best_score = score
            best_cost = cost
    if best_cost is None or best_score < 0.30:
        return None, 0.0
    sat_bonus = _clamp01((sat - _GREY_MAX_SAT) / 120.0) * 0.10
    return best_cost, _clamp01(best_score + sat_bonus)


def analyze_cost_tier_bar(crop: Any) -> Dict[str, Any]:
    """底部费用色带完整诊断输出（供单测 / 日志排查）。"""
    out: Dict[str, Any] = {
        "cost": None,
        "confidence": 0.0,
        "band_rows": None,
        "hue": None,
        "sat": None,
        "val": None,
        "reason": "",
    }
    bgr = _as_bgr(crop)
    if bgr is None:
        out["reason"] = "invalid_crop"
        return out
    h, w = bgr.shape[:2]
    if h < 20 or w < 20:
        out["reason"] = "crop_too_small"
        return out
    if is_blank_slot_crop(bgr):
        # 空槽占位符底色（实测紫底）绝不能被当成费用色带
        out["reason"] = "blank_slot"
        return out
    y_from = int(round(h * 0.86))
    x0 = int(round(w * 0.14))
    x1 = max(x0 + 2, int(round(w * 0.86)))
    strip = bgr[y_from:h, x0:x1]
    if strip.shape[0] < 3 or strip.shape[1] < 4:
        out["reason"] = "strip_too_small"
        return out
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    rows: List[Tuple[int, float, float, float, float]] = []
    for dy in range(strip.shape[0]):
        mh, ms, mv, rr = _row_color_stats(hsv[dy])
        rows.append((dy, mh, ms, mv, rr))
    # 明度下限 90：卡牌最外层描边实测 V≈59~75（易被误当灰色带），真实费用色带 V>=95
    eligible = [r for r in rows if r[3] >= 90.0 and r[4] >= 0.88]
    if not eligible:
        out["reason"] = "no_uniform_band"
        return out
    runs: List[List[Tuple[int, float, float, float, float]]] = []
    cur = [eligible[0]]
    for prev, nxt in zip(eligible, eligible[1:]):
        if nxt[0] - prev[0] <= 1:
            cur.append(nxt)
        else:
            runs.append(cur)
            cur = [nxt]
    runs.append(cur)
    min_len = max(2, int(round(h * 0.012)))
    runs = [r for r in runs if len(r) >= min_len]
    if not runs:
        out["reason"] = "band_too_thin"
        return out
    band = runs[-1]
    sel0 = y_from + band[0][0]
    sel1 = y_from + band[-1][0] + 1
    band_px = bgr[sel0:sel1, x0:x1]
    band_hsv = cv2.cvtColor(band_px, cv2.COLOR_BGR2HSV)
    mh, ms, mv, rr = _row_color_stats(band_hsv.reshape(-1, 3))
    out["band_rows"] = (sel0, sel1)
    out["hue"] = round(mh, 2)
    out["sat"] = round(ms, 2)
    out["val"] = round(mv, 2)
    cost, conf = _classify_cost_color(mh, ms, mv)
    if cost is None:
        out["reason"] = "unclassified_color"
        return out
    if len(band) < max(3, min_len + 1):
        conf *= 0.75
    if rr < 0.95:
        conf *= 0.85
    out["cost"] = int(cost)
    out["confidence"] = round(_clamp01(conf), 4)
    return out


def detect_cost_tier_bar(crop: Any) -> Tuple[Optional[int], float]:
    """识别卡牌底部费用色带 -> (1~5 或 None, 置信度)。"""
    info = analyze_cost_tier_bar(crop)
    cost = info.get("cost")
    conf = float(info.get("confidence") or 0.0)
    if cost is None:
        return None, 0.0
    return int(cost), conf


# ---------------------------------------------------------------------------
# 3. 动态角标温和掩码
# ---------------------------------------------------------------------------
# 左上角绿色推荐大拇指：游戏内出现、图库模板中不存在，是纯干扰角标
_RECOMMEND_REGION = (0.02, 0.02, 0.34, 0.34)
# 右上角站位图标区域（图库模板自带，默认不屏蔽）
_BADGE_REGION = (0.60, 0.02, 0.99, 0.36)
_OVERLAY_CATEGORIES = ("characters_low", "characters", "slot_front", "slot_bench", "board")


def _fill_region(
    crop: np.ndarray,
    region: Tuple[float, float, float, float],
    fill: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """把相对区域填充为给定颜色（默认取卡牌左右边缘中位色），返回副本。"""
    out = crop.copy()
    h, w = out.shape[:2]
    rx0, ry0, rx1, ry1 = region
    x0, y0 = max(0, int(round(w * rx0))), max(0, int(round(h * ry0)))
    x1, y1 = min(w, int(round(w * rx1))), min(h, int(round(h * ry1)))
    if x1 <= x0 or y1 <= y0:
        return out
    if fill is None:
        edge_w = max(1, int(round(w * 0.03)))
        edge = np.concatenate(
            [out[:, :edge_w].reshape(-1, 3), out[:, -edge_w:].reshape(-1, 3)], axis=0
        )
        fill = tuple(int(v) for v in np.median(edge, axis=0))
    out[y0:y1, x0:x1] = np.array(fill, dtype=out.dtype)
    return out


def mask_dynamic_overlays(
    crop: Any,
    category: str = "",
    *,
    mask_recommend: bool = False,
    mask_badge: bool = False,
) -> np.ndarray:
    """温和屏蔽高频动态角标，返回新图（不修改入参）；默认全关=恒等映射。

    实机实测（shot_0020_135952.png 的 5 个 bench 槽位 + 真实 DINOv2 模板）：
    只屏蔽左上角绿色推荐大拇指时 Top-1 全部不变，但相似度 1 升 3 降
    （bench1 +0.013 / bench2 -0.044 / bench4 -0.101 / bench5 -0.063），
    说明未重训的 DINOv2 模板对齐会被掩码破坏；因此两项掩码均默认关闭，
    仅在「查询与模板同步掩码 + 重抽特征」时才作为可选增强开启。
    """
    bgr = _as_bgr(crop)
    if bgr is None:
        return crop if isinstance(crop, np.ndarray) else np.zeros((1, 1, 3), dtype=np.uint8)
    cat = str(category or "")
    if cat and cat not in _OVERLAY_CATEGORIES:
        return bgr
    out = bgr
    if mask_recommend:
        out = _fill_region(out, _RECOMMEND_REGION)
    if mask_badge:
        out = _fill_region(out, _BADGE_REGION)
    return out


def is_visually_empty_item_crop(
    crop: Any, *, std_thresh: float = 11.0, edge_thresh: float = 0.055
) -> bool:
    """判定 item 槽位是否为视觉空槽（近乎纯色且几乎无边缘）。

    用于替代「相似度低于阈值即判空」的旧逻辑，避免补给界面真实装备被误判 empty。
    """
    bgr = _as_bgr(crop)
    if bgr is None:
        return True
    h, w = bgr.shape[:2]
    if h < 16 or w < 16:
        return True
    inner = bgr[int(h * 0.12) : int(h * 0.88), int(w * 0.12) : int(w * 0.88)]
    if inner.size < 64:
        return True
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) >= std_thresh:
        return False
    edges = cv2.Canny(gray, 40, 110)
    return float(edges.mean() / 255.0) < edge_thresh


def item_aspect_variants(crop: Any, *, max_variants: int = 3) -> List[np.ndarray]:
    """对竖长 / 横长的 item 裁切生成若干正方形窗口变体（对齐方形图标模板）。

    实测竖长补给卡若不归一到方形，items 检索相似度会从 0.90+ 塌陷到 0.35~0.44，
    进而被误判为空槽。
    """
    bgr = _as_bgr(crop)
    if bgr is None:
        return []
    h, w = bgr.shape[:2]
    if h < 24 or w < 24:
        return []
    aspect = w / float(max(1, h))
    if 0.80 <= aspect <= 1.25:
        return []
    side = min(h, w)
    slack = abs(h - w)
    if slack < max(6, int(round(side * 0.18))):
        return []
    variants: List[np.ndarray] = []
    for frac in (0.0, 0.18, 0.36)[:max_variants]:
        if h > w:
            ys = int(round((h - side) * frac))
            variants.append(np.ascontiguousarray(bgr[ys : ys + side, 0:side]))
        else:
            xs = int(round((w - side) * frac))
            variants.append(np.ascontiguousarray(bgr[0:side, xs : xs + side]))
    return variants


# ---------------------------------------------------------------------------
# 4. 61 角色 (cost, position) 结构映射表 + 候选重排惩罚
# ---------------------------------------------------------------------------
_PRIOR_LOCK = threading.RLock()
_PRIOR_CACHE: Dict[str, Any] = {"by_name": {}, "alias": {}, "files": {}}


def _data_dir_candidates() -> List[str]:
    """返回可能的数据目录（兼容工作目录 / 打包运行目录）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    roots: List[str] = []
    cur = here
    for _ in range(6):
        cand = os.path.join(cur, "data")
        if os.path.isdir(cand):
            roots.append(cand)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return roots


def _load_json_first(names: Sequence[str]) -> Any:
    """按 mtime 缓存读取第一个存在的数据文件。"""
    for data_dir in _data_dir_candidates():
        for name in names:
            path = os.path.join(data_dir, name)
            if not os.path.isfile(path):
                continue
            try:
                key = (path, os.stat(path).st_mtime_ns)
                files = _PRIOR_CACHE.get("files") or {}
                if key in files:
                    return files[key]
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                with _PRIOR_LOCK:
                    files = _PRIOR_CACHE.setdefault("files", {})
                    files[key] = data
                    while len(files) > 8:
                        files.pop(next(iter(files)))
                return data
            except Exception as exc:
                logger.debug("结构先验读取 %s 失败: %s", path, exc)
                continue
    return {}


def load_character_structure_map(force: bool = False) -> Dict[str, Dict[str, Any]]:
    """构建 (角色名 / 图库别名) -> {cost, position} 映射表。"""
    if not force:
        cached = _PRIOR_CACHE.get("by_name") or {}
        if cached:
            return cached
    table: Dict[str, Dict[str, Any]] = {}
    raw_chars = _load_json_first(("characters.json",))
    if isinstance(raw_chars, list):
        for item in raw_chars:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            try:
                cost = int(item.get("cost") or 0)
            except (TypeError, ValueError):
                cost = 0
            position = str(item.get("position") or "").strip()
            if position not in KNOWN_POSITIONS:
                position = ""
            entry = {"cost": cost if cost > 0 else None, "position": position or None}
            table[name] = entry
            for alias in item.get("aliases") or ():
                al = str(alias or "").strip()
                if al and al not in table:
                    table[al] = entry
    alias_map = _load_json_first(("character_alias.json",))
    if isinstance(alias_map, dict):
        for key, val in alias_map.items():
            k = str(key or "").strip()
            v = str(val or "").strip()
            if k and v and v in table and k not in table:
                table[k] = table[v]
    if table:
        with _PRIOR_LOCK:
            _PRIOR_CACHE["by_name"] = table
            _PRIOR_CACHE["alias"] = alias_map if isinstance(alias_map, dict) else {}
    return table


def resolve_structure(candidate_name: str) -> Tuple[Optional[int], Optional[str]]:
    """按候选名（图库标签或中文名）解析 (cost, position)。"""
    name = str(candidate_name or "").strip()
    if not name:
        return None, None
    table = load_character_structure_map()
    entry = table.get(name)
    if entry is None:
        with _PRIOR_LOCK:
            alias_map = _PRIOR_CACHE.get("alias") or {}
        mapped = str(alias_map.get(name) or "").strip()
        if mapped:
            entry = table.get(mapped)
    if not isinstance(entry, dict):
        return None, None
    cost = entry.get("cost")
    position = entry.get("position")
    return (int(cost) if isinstance(cost, int) else None), (str(position) if position else None)


def position_penalty(
    detected_position: Optional[str],
    detected_conf: float,
    candidate_position: Optional[str],
) -> float:
    """站位结构先验惩罚系数（乘到候选相似度上，1.0 表示不惩罚）。

    站位图标显示「该行可用」，等价于角色自身 position 属性：
    - 高置信检出后排：对前后排 / 前排候选显著降权，杜绝 zgnqg 与 kldl / bl 互换；
    - 高置信检出前后排：对纯后排 / 纯前排候选降权；
    - 高置信检出前排：对后排候选最重降权。
    """
    if not detected_position or detected_position not in KNOWN_POSITIONS:
        return 1.0
    if not candidate_position or candidate_position not in KNOWN_POSITIONS:
        return 1.0
    if candidate_position == detected_position:
        return 1.0
    strength = _clamp01((float(detected_conf) - 0.50) / 0.40)
    if strength <= 0.0:
        return 1.0
    if detected_position == POSITION_BACK:
        base = 0.55 if candidate_position == POSITION_BOTH else 0.30
    elif detected_position == POSITION_FRONT:
        base = 0.62 if candidate_position == POSITION_BOTH else 0.30
    else:
        base = 0.55
    return float(1.0 - strength * (1.0 - base))


def cost_penalty(
    detected_cost: Optional[int],
    detected_conf: float,
    candidate_cost: Optional[int],
) -> float:
    """费用结构先验的温和惩罚系数（费用信息噪声更大，仅作温和调整）。"""
    if not detected_cost or not candidate_cost:
        return 1.0
    if int(detected_cost) == int(candidate_cost):
        return 1.0
    strength = _clamp01((float(detected_conf) - 0.55) / 0.35)
    if strength <= 0.0:
        return 1.0
    gap = abs(int(detected_cost) - int(candidate_cost))
    base = 0.90 if gap == 1 else 0.78
    return float(1.0 - strength * (1.0 - base))


def rerank_candidates_with_priors(
    candidates: Sequence[Dict[str, Any]],
    *,
    detected_position: Optional[str] = None,
    position_conf: float = 0.0,
    detected_cost: Optional[int] = None,
    cost_conf: float = 0.0,
) -> List[Dict[str, Any]]:
    """按结构先验对候选重排，返回新列表（每项附 structural_score / *_penalty）。"""
    if not candidates:
        return []
    if not detected_position and not detected_cost:
        return list(candidates)
    rescored: List[Tuple[float, int, Dict[str, Any]]] = []
    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            continue
        sim = float(cand.get("similarity", 0.0) or 0.0)
        name = cand.get("canonical_name") or cand.get("name") or ""
        cand_cost, cand_pos = resolve_structure(str(name))
        p_pen = position_penalty(detected_position, position_conf, cand_pos)
        c_pen = cost_penalty(detected_cost, cost_conf, cand_cost)
        item = dict(cand)
        item["structural_score"] = round(sim * p_pen * c_pen, 6)
        item["position_penalty"] = round(p_pen, 4)
        item["cost_penalty"] = round(c_pen, 4)
        item["structural_position"] = cand_pos
        item["structural_cost"] = cand_cost
        rescored.append((item["structural_score"], -idx, item))
    rescored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [item for _score, _neg_idx, item in rescored]


def analyze_card_structure(crop: Any, category: str = "") -> Dict[str, Any]:
    """一次调用同时给出站位图标 + 费用色带的结构先验诊断结果。"""
    pos_info = analyze_position_badge(crop)
    cost_info = analyze_cost_tier_bar(crop)
    return {
        "position": pos_info.get("position"),
        "position_confidence": float(pos_info.get("confidence") or 0.0),
        "cost": cost_info.get("cost"),
        "cost_confidence": float(cost_info.get("confidence") or 0.0),
        "category": str(category or ""),
        "position_detail": pos_info,
        "cost_detail": cost_info,
    }


__all__ = [
    "POSITION_FRONT",
    "POSITION_BACK",
    "POSITION_BOTH",
    "KNOWN_POSITIONS",
    "COST_TIER_NAMES",
    "detect_position_badge",
    "analyze_position_badge",
    "detect_cost_tier_bar",
    "analyze_cost_tier_bar",
    "analyze_card_structure",
    "mask_dynamic_overlays",
    "is_blank_slot_crop",
    "is_visually_empty_item_crop",
    "item_aspect_variants",
    "load_character_structure_map",
    "resolve_structure",
    "position_penalty",
    "cost_penalty",
    "rerank_candidates_with_priors",
]
