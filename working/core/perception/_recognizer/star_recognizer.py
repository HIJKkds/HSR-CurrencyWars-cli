# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/star_recognizer.py - 基于去背景 1~4 星透明模板的角色星级识别器

针对 `slot_front` / `slot_bench` 角色切片底部居中星标区域（y∈[0.68, 0.96]），
结合：
1. 去背景 1~4 星 RGBA 模板的多尺度带遮罩模板匹配（`cv2.matchTemplate(..., mask=...)`）；
2. 底部星标带金色前景轮廓的精确率/召回率（Dice F1）一致性评分（杜绝 1 星模板误命中 2/3/4 星局部）；
3. 水平金色投影波峰数辅助校验；
输出 1~4 星置信度与后验概率分布 `{1: p1, 2: p2, 3: p3, 4: p4}`，单槽位耗时 < 1 ms。
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STAR_TEMPLATE_DIR = PROJECT_ROOT / "assets" / "templates" / "stars"


@dataclass(frozen=True)
class StarEstimate:
    star: int
    confidence: float
    probs: Dict[int, float]
    raw_scores: Dict[int, float]
    detected_peaks: int = 0


def extract_gold_star_mask(bgr: np.ndarray) -> np.ndarray:
    """在底部星标 ROI 内提取暖金色四角星前景二值掩码（剔除暗暖色肤色/服饰背景）。"""
    if bgr is None or bgr.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    f = bgr.astype(np.float32)
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)

    warm_diff = r - b
    is_core = (v >= 225.0) & (r >= 232.0) & (g >= 205.0) & (warm_diff >= 18.0)
    is_gold_rim = (
        (h >= 12.0)
        & (h <= 36.0)
        & (s >= 100.0)
        & (v >= 195.0)
        & (r >= 210.0)
        & (g >= 145.0)
        & (warm_diff >= 68.0)
    )
    mask = (is_core | is_gold_rim).astype(np.uint8)
    if mask.shape[0] >= 5 and mask.shape[1] >= 5:
        k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    return mask


def extract_cyan_star_mask(bgr: np.ndarray) -> np.ndarray:
    """在底部星标 ROI 内提取冰蓝/青色四角星前景掩码（用于高阶/赋能/蓝框星标，如 3 星瓦尔特、2 星开拓者）。"""
    if bgr is None or bgr.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    f = bgr.astype(np.float32)
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)

    cool_diff = b - r
    is_cyan_rim = (
        (h >= 82.0)
        & (h <= 126.0)
        & (s >= 40.0)
        & (v >= 180.0)
        & (b >= 195.0)
        & (g >= 165.0)
        & (cool_diff >= 24.0)
    )
    is_bright_core = (v >= 225.0) & (b >= 220.0) & (g >= 215.0) & (r >= 185.0)
    # 仅保留紧贴青蓝光晕的白芯，防止普通白衣服误触发
    rim_u8 = is_cyan_rim.astype(np.uint8)
    if rim_u8.sum() == 0:
        return np.zeros_like(rim_u8)
    rim_dil = cv2.dilate(rim_u8, np.ones((7, 7), dtype=np.uint8), iterations=1)
    mask = ((is_cyan_rim) | (is_bright_core & (rim_dil > 0))).astype(np.uint8)
    if mask.shape[0] >= 5 and mask.shape[1] >= 5:
        k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    return mask


def _count_horizontal_star_peaks(gold_mask: np.ndarray, approx_star_h: float) -> int:
    """沿水平方向投影金色星标掩码，统计满足最小星距的波峰个数（1~4）。"""
    if gold_mask.size == 0:
        return 0
    col_profile = gold_mask.sum(axis=0).astype(np.float32)
    max_v = float(col_profile.max()) if col_profile.size else 0.0
    if max_v < max(3.0, approx_star_h * 0.25):
        return 0
    # 轻微高斯平滑避免单像素毛刺导致双峰
    smooth = cv2.GaussianBlur(col_profile.reshape(1, -1), (5, 1), 1.0).ravel()
    thresh = max(2.5, float(smooth.max()) * 0.42)
    min_dist = max(4, int(round(approx_star_h * 0.72)))

    # 寻找所有局部极大值并按高度贪心 NMS
    raw_peaks: List[Tuple[float, int]] = []
    n = len(smooth)
    for x in range(1, n - 1):
        if smooth[x] >= thresh and smooth[x] >= smooth[x - 1] and smooth[x] >= smooth[x + 1]:
            raw_peaks.append((float(smooth[x]), x))
    raw_peaks.sort(reverse=True)
    selected: List[int] = []
    for _, px in raw_peaks:
        if all(abs(px - sx) >= min_dist for sx in selected):
            selected.append(px)
    return min(4, len(selected))


class StarTemplateRecognizer:
    """单例缓存的 1~4 星透明模板识别引擎（支持任意分辨率自适应缩放）。"""

    _lock = threading.Lock()
    _instance: Optional["StarTemplateRecognizer"] = None

    def __init__(self, template_dir: Optional[Path] = None) -> None:
        self.template_dir = Path(template_dir) if template_dir is not None else DEFAULT_STAR_TEMPLATE_DIR
        self._templates: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # k -> (bgr, alpha_u8)
        self._loaded = False

    @classmethod
    def get_default(cls) -> "StarTemplateRecognizer":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return bool(self._templates)
        self._loaded = True
        for k in (1, 2, 3, 4):
            p = self.template_dir / f"star_{k}.png"
            if not p.is_file():
                continue
            arr = np.fromfile(str(p), dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if im is None or im.ndim != 3 or im.shape[2] < 4:
                continue
            bgr = im[:, :, :3].copy()
            alpha = im[:, :, 3].copy()
            self._templates[k] = (bgr, alpha)
        return bool(self._templates)

    @property
    def is_ready(self) -> bool:
        return self._ensure_loaded()

    def estimate_from_slot_crop(self, slot_bgr: np.ndarray) -> StarEstimate:
        """直接对单个角色切片（slot_front / slot_bench）识别 1~4 星。"""
        neutral = StarEstimate(
            star=1,
            confidence=0.0,
            probs={1: 0.70, 2: 0.15, 3: 0.10, 4: 0.05},
            raw_scores={1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
            detected_peaks=0,
        )
        if slot_bgr is None or slot_bgr.size == 0 or slot_bgr.ndim < 3:
            return neutral
        if not self._ensure_loaded():
            return neutral

        sh, sw = slot_bgr.shape[:2]
        if sh < 24 or sw < 20:
            return neutral

        # 角色切片底部居中星标区域（4 星宽度接近整张槽位宽度，因此水平取全宽 [0, sw]）
        y1 = max(0, int(round(sh * 0.68)))
        y2 = min(sh, int(round(sh * 0.96)))
        roi = slot_bgr[y1:y2, 0:sw, :3]
        rh, rw = roi.shape[:2]
        if rh < 8 or rw < 12:
            return neutral

        exp_star_h = max(8.0, sh * 0.145)

        def _filter_star_blobs(raw_mask: np.ndarray) -> np.ndarray:
            num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
            out_m = np.zeros_like(raw_mask)
            for lbl in range(1, num_l):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                bx = int(stats[lbl, cv2.CC_STAT_LEFT])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                cx = float(centroids[lbl][0])
                cy = float(centroids[lbl][1])
                if area < max(10, int(exp_star_h * exp_star_h * 0.08)):
                    continue
                # 过滤整条底部边框、贴左右竖边的光环特效/蓝框竖线（如瓦尔特两侧主角光环火翼、蓝框边框）
                if bh > rh * 0.94 and bw > rw * 0.85:
                    continue
                if (bx <= 4 or (bx + bw) >= rw - 4) and bw < rw * 0.24:
                    continue
                if bh > rh * 0.78 and (cx < rw * 0.14 or cx > rw * 0.86):
                    continue
                if bw > rw * 0.82 and bh < max(5, int(exp_star_h * 0.35)):
                    continue
                if cy < rh * 0.12 or cy > rh * 0.92:
                    continue
                out_m[labels == lbl] = 1
            return out_m

        # 同时提取暖金星标与冰蓝/青色星标，按底部中央星标区 [0.18..0.82] 内的有效能量择优（免疫两侧光环火翼干扰）
        gold_clean = _filter_star_blobs(extract_gold_star_mask(roi))
        cyan_clean = _filter_star_blobs(extract_cyan_star_mask(roi))
        cx1, cx2 = int(round(rw * 0.18)), int(round(rw * 0.82))
        cy1, cy2 = int(round(rh * 0.20)), int(round(rh * 0.92))
        gold_center_px = int(gold_clean[cy1:cy2, cx1:cx2].sum())
        cyan_center_px = int(cyan_clean[cy1:cy2, cx1:cx2].sum())

        if cyan_center_px > gold_center_px and cyan_center_px >= max(16, int(exp_star_h * exp_star_h * 0.15)):
            clean_gold = cyan_clean
            total_gold_px = int(cyan_clean.sum())
            palette = "cyan"
        else:
            clean_gold = gold_clean
            total_gold_px = int(gold_clean.sum())
            palette = "gold"

        if total_gold_px < max(12, int(exp_star_h * exp_star_h * 0.12)):
            return neutral

        ys_g, xs_g = np.where(clean_gold > 0)
        obs_h = float(ys_g.max() - ys_g.min() + 1)
        obs_w = float(xs_g.max() - xs_g.min() + 1)
        obs_cy = float(ys_g.min() + ys_g.max()) * 0.5

        # 自适应确定候选星高尺度（围绕期望高度 exp_star_h 取紧凑 3 档多尺度，兼顾任意分辨率且提速 ~40%）
        candidate_heights = sorted({
            max(8, min(rh - 1, int(round(exp_star_h * f))))
            for f in (0.90, 1.0, 1.10)
            if 8 <= int(round(exp_star_h * f)) < rh
        })
        if not candidate_heights:
            candidate_heights = [max(8, rh - 2)]

        peaks = _count_horizontal_star_peaks(clean_gold, exp_star_h)
        clean_gold_bool = clean_gold > 0
        clean_gold_f32 = clean_gold.astype(np.float32)

        scaled_cache = getattr(self, "_scaled_cache", None)
        if scaled_cache is None:
            scaled_cache = {}
            self._scaled_cache = scaled_cache

        best_scores: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        for k in (1, 2, 3, 4):
            tmpl_pair = self._templates.get(k)
            if tmpl_pair is None:
                continue
            t_bgr_orig, t_alpha_orig = tmpl_pair
            th0, tw0 = t_bgr_orig.shape[:2]
            best_k = 0.0

            for th in candidate_heights:
                scale = th / float(max(1, th0))
                tw = max(6, int(round(tw0 * scale)))
                if th > rh or tw > rw:
                    continue
                ckey = (k, tw, th, palette)
                cached_t = scaled_cache.get(ckey)
                if cached_t is None:
                    t_bgr = cv2.resize(t_bgr_orig, (tw, th), interpolation=cv2.INTER_AREA)
                    if palette == "cyan":
                        t_bgr = t_bgr[:, :, ::-1].copy()
                    t_alpha = cv2.resize(t_alpha_orig, (tw, th), interpolation=cv2.INTER_AREA)
                    t_mask = np.where(t_alpha >= 48, np.uint8(255), np.uint8(0))
                    t_mask_f32 = (t_mask > 0).astype(np.float32)
                    t_mask_bool = t_mask > 0
                    t_mask_area = int(t_mask_bool.sum())
                    cached_t = (t_bgr, t_mask, t_mask_f32, t_mask_bool, t_mask_area)
                    if len(scaled_cache) < 256:
                        scaled_cache[ckey] = cached_t
                t_bgr, t_mask, t_mask_f32, t_mask_bool, pred_area = cached_t
                if pred_area < 10:
                    continue

                # 1. 带透明遮罩的欧氏色差匹配 (1 - TM_SQDIFF_NORMED)：严格拒绝平色背景（无 TM_CCORR 灰底假阳性）
                try:
                    sqdiff_map = cv2.matchTemplate(roi, t_bgr, cv2.TM_SQDIFF_NORMED, mask=t_mask)
                    shape_map = cv2.matchTemplate(clean_gold_f32, t_mask_f32, cv2.TM_CCOEFF_NORMED)
                except cv2.error:
                    continue
                if sqdiff_map.size == 0 or shape_map.size == 0:
                    continue
                color_map = np.clip(1.0 - np.nan_to_num(sqdiff_map, nan=1.0, posinf=1.0, neginf=1.0), 0.0, 1.0)
                shape_pos = np.clip(np.nan_to_num(shape_map, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
                joint_map = 0.45 * color_map + 0.55 * shape_pos

                # 限制匹配中心靠近 ROI 水平中央（|cx - rw/2| <= 0.22 * rw），防侧边高亮误匹配
                out_h, out_w = joint_map.shape[:2]
                valid_x1 = max(0, int(round(rw * 0.5 - tw * 0.5 - rw * 0.22)))
                valid_x2 = min(out_w, int(round(rw * 0.5 - tw * 0.5 + rw * 0.22)) + 1)
                if valid_x2 <= valid_x1:
                    valid_x1, valid_x2 = 0, out_w
                sub_res = joint_map[:, valid_x1:valid_x2]
                _, _, _, max_loc = cv2.minMaxLoc(sub_res)
                mx = valid_x1 + int(max_loc[0])
                my = int(max_loc[1])
                tmpl_color = float(color_map[my, mx])
                tmpl_shape = float(shape_pos[my, mx])

                # 2. 全局星标轮廓 Dice F1（切片内直接求交，零整图分配）
                inter = int(np.logical_and(t_mask_bool, clean_gold_bool[my : my + th, mx : mx + tw]).sum())
                denom = pred_area + total_gold_px
                mask_f1 = (2.0 * inter / float(denom)) if denom > 0 else 0.0

                # 3. 宽度比一致性 + 波峰数一致性
                width_ratio = min(obs_w, float(tw)) / max(1.0, max(obs_w, float(tw)))
                peak_bonus = 1.0 if (peaks > 0 and peaks == k) else (0.35 if (peaks > 0 and abs(peaks - k) == 1) else 0.0)

                # 垂直位置接近实测星心加分
                match_cy = my + th * 0.5
                y_align = max(0.0, 1.0 - abs(match_cy - obs_cy) / max(6.0, float(th)))

                combined = (
                    0.20 * tmpl_color
                    + 0.16 * tmpl_shape
                    + 0.40 * mask_f1
                    + 0.10 * width_ratio
                    + 0.10 * peak_bonus
                    + 0.04 * y_align
                )
                if combined > best_k:
                    best_k = combined

            best_scores[k] = round(best_k, 4)

        best_star = max(best_scores.keys(), key=lambda s: best_scores[s])
        top_score = best_scores[best_star]
        if top_score < 0.36:
            return neutral

        # 温度缩放 Softmax 生成校准后验概率（供 DiscrepancyArbiter 多帧贝叶斯仲裁使用）
        temp = 0.065
        exps = {k: math.exp((best_scores[k] - top_score) / temp) for k in (1, 2, 3, 4)}
        z = sum(exps.values()) or 1.0
        probs = {k: round(exps[k] / z, 4) for k in (1, 2, 3, 4)}
        conf = round(min(0.99, max(0.0, probs[best_star] * min(1.0, top_score / 0.72))), 4)

        return StarEstimate(
            star=best_star,
            confidence=conf,
            probs=probs,
            raw_scores=best_scores,
            detected_peaks=peaks,
        )

    def estimate_from_frame(self, frame: np.ndarray, box: Sequence[float]) -> StarEstimate:
        """从整帧画面与槽位边界框 [x1, y1, x2, y2] 裁剪并识别 1~4 星。"""
        if frame is None or frame.size == 0 or not box or len(box) < 4:
            return StarEstimate(
                star=1,
                confidence=0.0,
                probs={1: 0.70, 2: 0.15, 3: 0.10, 4: 0.05},
                raw_scores={1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
            )
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(round(float(box[0])))))
        y1 = max(0, min(h - 1, int(round(float(box[1])))))
        x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
        y2 = max(y1 + 1, min(h, int(round(float(box[3])))))
        return self.estimate_from_slot_crop(frame[y1:y2, x1:x2])


__all__ = [
    "StarEstimate",
    "StarTemplateRecognizer",
    "extract_gold_star_mask",
    "DEFAULT_STAR_TEMPLATE_DIR",
]
