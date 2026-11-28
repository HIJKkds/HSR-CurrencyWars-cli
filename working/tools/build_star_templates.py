# -*- coding: utf-8 -*-
"""
tools/build_star_templates.py - 从实机 1 星 / 2 星参考切片过滤背景并合成 1~4 星透明 RGBA 模板

规则（按用户指定）：
1. 对 1 星和 2 星参考图过滤背景，提取纯净金色四角星前景与软 Alpha 遮罩；
2. 3 星模板 = 将过滤背景后的 1 星模板往左、往右各复制一个（按 2 星实测星距 pitch）；
3. 4 星模板 = 将过滤背景后的 2 星模板往左、往右各复制一个（保持原 2 星间距，左右各延展一颗星）。
输出目录：`assets/templates/stars/star_{1,2,3,4}.png` + `meta.json`。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "assets" / "templates" / "stars"


def _read_bgra(path: Path) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def _write_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {path}")
    buf.tofile(str(path))


def extract_star_rgba(img_bgra: np.ndarray, *, expected_stars: int = 1) -> np.ndarray:
    """
    过滤掉人物/服饰背景，仅保留高亮暖金四角星主体（输出紧裁切 RGBA，透明背景）。
    """
    bgr = img_bgra[:, :, :3].astype(np.float32)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    hsv = cv2.cvtColor(img_bgra[:, :, :3], cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)

    # 金色星标物理特征（严格剔除暗暖色皮肤/衣领背景）：
    # 1. 核心高光区：极高亮度(V>=232)且偏暖金(R>=240, G>=215, R-B>=20)
    # 2. 金橙发光外缘：强暖金(H∈[14,34])、高饱和(S>=115)、高亮(V>=205)、R>=220 且 R-B>=80
    warm_diff = r - b
    is_core = (v >= 232.0) & (r >= 240.0) & (g >= 212.0) & (warm_diff >= 20.0)
    is_gold_rim = (
        (h >= 14.0)
        & (h <= 34.0)
        & (s >= 115.0)
        & (v >= 205.0)
        & (r >= 220.0)
        & (g >= 155.0)
        & (warm_diff >= 80.0)
    )
    hard_mask = (is_core | is_gold_rim).astype(np.uint8)

    # 形态学清理零星噪点，保留四角星尖端
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    hard_mask = cv2.morphologyEx(hard_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 仅保留中心最主要的星标连通域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(hard_mask, connectivity=8)
    H_img, W_img = hard_mask.shape
    keep_mask = np.zeros_like(hard_mask)
    if num_labels > 1:
        comps = []
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            if area < 16:
                continue
            dist_center = abs(cy - H_img * 0.52) / max(1.0, float(H_img))
            if dist_center > 0.36:
                continue
            comps.append((area, lbl))
        comps.sort(reverse=True)
        if comps:
            max_area = comps[0][0]
            for area, lbl in comps[: max(1, expected_stars)]:
                if area >= max_area * 0.35:
                    keep_mask[labels == lbl] = 1

    # 几何四芒星对称门控：按星心叠加超椭圆/四芒星包络 (|dx/rx|^0.68 + |dy/ry|^0.68 <= 1.08)，彻底消除任何残余背景渗色
    ys_k, xs_k = np.where(keep_mask > 0)
    if len(xs_k) > 0:
        cy_star = float(ys_k.min() + ys_k.max()) * 0.5
        ry_star = max(6.0, float(ys_k.max() - ys_k.min()) * 0.52)
        col_sum = keep_mask.sum(axis=0)
        if expected_stars == 1:
            centers_x = [float(np.argmax(col_sum))]
            rx_star = max(6.0, float(xs_k.max() - xs_k.min()) * 0.52)
        else:
            mid = len(col_sum) // 2
            c_left = float(np.argmax(col_sum[:mid]))
            c_right = float(mid + np.argmax(col_sum[mid:]))
            centers_x = [c_left, c_right]
            rx_star = max(6.0, (c_right - c_left) * 0.54)
        yy, xx = np.mgrid[0:H_img, 0:W_img].astype(np.float32)
        astroid_gate = np.zeros((H_img, W_img), dtype=np.uint8)
        for cx_s in centers_x:
            dist = (np.abs(xx - cx_s) / rx_star) ** 0.72 + (np.abs(yy - cy_star) / ry_star) ** 0.72
            astroid_gate[dist <= 1.06] = 1
        keep_mask = (keep_mask & astroid_gate).astype(np.uint8)

    # 生成柔和抗锯齿 Alpha：内部 255，边缘 1px 过渡，外部严格为 0
    alpha_f = keep_mask.astype(np.float32)
    alpha_soft = cv2.GaussianBlur(alpha_f, (3, 3), 0.65)
    # 保证硬掩码内部不透明，外部严格截断避免背景渗漏
    dilated_gate = cv2.dilate(keep_mask, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(np.float32)
    alpha_final = np.clip(np.maximum(alpha_f, alpha_soft * dilated_gate) * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha_final[alpha_final < 32] = 0

    ys, xs = np.where(alpha_final > 0)
    if len(xs) == 0:
        raise RuntimeError("未能从参考图中提取到有效的金色星标区域")
    x1, x2 = max(0, int(xs.min()) - 1), min(W_img, int(xs.max()) + 2)
    y1, y2 = max(0, int(ys.min()) - 1), min(H_img, int(ys.max()) + 2)

    out = np.zeros((y2 - y1, x2 - x1, 4), dtype=np.uint8)
    crop_bgr = img_bgra[y1:y2, x1:x2, :3]
    crop_a = alpha_final[y1:y2, x1:x2]
    # 透明像素 BGR 清零，防止后续 resize / 模板匹配混入背景 RGB
    out[:, :, :3] = np.where(crop_a[:, :, None] > 0, crop_bgr, 0)
    out[:, :, 3] = crop_a
    return out


def _composite_rgba(dst: np.ndarray, src: np.ndarray, offset_x: int, offset_y: int) -> None:
    """将带透明通道的星标精灵叠加到目标画布（重叠星尖处取更亮/更高 Alpha）。"""
    sh, sw = src.shape[:2]
    dh, dw = dst.shape[:2]
    x1 = max(0, offset_x)
    y1 = max(0, offset_y)
    x2 = min(dw, offset_x + sw)
    y2 = min(dh, offset_y + sh)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - offset_x, y1 - offset_y
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)

    dst_roi = dst[y1:y2, x1:x2]
    src_roi = src[sy1:sy2, sx1:sx2]

    # 对触碰的发光星尖采用逐像素取大（保留星辉自然衔接，不发灰）
    use_src = src_roi[:, :, 3] > dst_roi[:, :, 3]
    dst_roi[:, :, :3] = np.where(use_src[:, :, None], src_roi[:, :, :3], np.maximum(dst_roi[:, :, :3], src_roi[:, :, :3]))
    dst_roi[:, :, 3] = np.maximum(dst_roi[:, :, 3], src_roi[:, :, 3])
    dst_roi[:, :, :3] = np.where(dst_roi[:, :, 3:4] > 0, dst_roi[:, :, :3], 0)


def _measure_two_star_pitch(star2_rgba: np.ndarray) -> int:
    col_sum = (star2_rgba[:, :, 3] > 64).sum(axis=0)
    mid = len(col_sum) // 2
    left_peak = int(np.argmax(col_sum[:mid]))
    right_peak = int(mid + np.argmax(col_sum[mid:]))
    pitch = max(8, right_peak - left_peak)
    return pitch


def build_all_star_templates(star1_src: Path, star2_src: Path, out_dir: Path = OUT_DIR) -> dict:
    raw1 = _read_bgra(star1_src)
    raw2 = _read_bgra(star2_src)

    star1 = extract_star_rgba(raw1, expected_stars=1)
    star2 = extract_star_rgba(raw2, expected_stars=2)

    # 统一 1 星与 2 星高度（以 2 星实测高度为基准，避免两张截图微小缩放差异）
    target_h = int(star2.shape[0])
    if star1.shape[0] != target_h:
        scale = target_h / float(star1.shape[0])
        new_w = max(8, int(round(star1.shape[1] * scale)))
        star1 = cv2.resize(star1, (new_w, target_h), interpolation=cv2.INTER_AREA)
        star1[:, :, :3] = np.where(star1[:, :, 3:4] > 24, star1[:, :, :3], 0)
        star1[:, :, 3] = np.where(star1[:, :, 3] > 24, star1[:, :, 3], 0)

    pitch = _measure_two_star_pitch(star2)
    s1_h, s1_w = star1.shape[:2]
    s2_h, s2_w = star2.shape[:2]

    # 3 星模板：1 星居中，往左复制 1 个 (-pitch)，往右复制 1 个 (+pitch)
    w3 = s1_w + 2 * pitch
    star3 = np.zeros((s1_h, w3, 4), dtype=np.uint8)
    _composite_rgba(star3, star1, 0, 0)
    _composite_rgba(star3, star1, pitch, 0)
    _composite_rgba(star3, star1, 2 * pitch, 0)

    # 4 星模板：2 星居中，往左复制 1 颗星 (-pitch)，往右复制 1 颗星 (+pitch)
    # （按用户说明：“两星往左往右分别复制一个”，用 2 星的左右半颗/单星按等距 pitch 向左右各扩 1 颗）
    left_star_from_2 = star2[:, : min(s2_w, pitch + 3), :].copy()
    right_star_from_2 = star2[:, max(0, s2_w - (pitch + 3)) :, :].copy()
    w4 = s2_w + 2 * pitch
    star4 = np.zeros((s2_h, w4, 4), dtype=np.uint8)
    _composite_rgba(star4, left_star_from_2, 0, 0)
    _composite_rgba(star4, star2, pitch, 0)
    _composite_rgba(star4, right_star_from_2, w4 - right_star_from_2.shape[1], 0)

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, img in ((1, star1), (2, star2), (3, star3), (4, star4)):
        _write_png(out_dir / f"star_{k}.png", img)

    meta = {
        "schema_version": "1.0",
        "pitch_px": int(pitch),
        "pitch_over_height": round(pitch / float(max(1, target_h)), 4),
        "templates": {
            "1": {"file": "star_1.png", "width": int(star1.shape[1]), "height": int(star1.shape[0])},
            "2": {"file": "star_2.png", "width": int(star2.shape[1]), "height": int(star2.shape[0])},
            "3": {"file": "star_3.png", "width": int(star3.shape[1]), "height": int(star3.shape[0])},
            "4": {"file": "star_4.png", "width": int(star4.shape[1]), "height": int(star4.shape[0])},
        },
        "roi_band": {
            "y_min_ratio": 0.68,
            "y_max_ratio": 0.96,
            "x_min_ratio": 0.04,
            "x_max_ratio": 0.96,
            "expected_star_height_ratio": 0.145,
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python tools/build_star_templates.py <star1_img> <star2_img>")
        raise SystemExit(2)
    info = build_all_star_templates(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(info, ensure_ascii=False, indent=2))
