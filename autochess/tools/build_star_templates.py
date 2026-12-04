# -*- coding: utf-8 -*-
"""从实机 1/2 星参考切片过滤背景，合成 1~4 星透明 RGBA 模板与 meta.json。"""
from __future__ import annotations
import json, pathlib, sys, cv2, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import imread_bgra, save_json
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "assets" / "templates" / "stars"
def _write_png(path: pathlib.Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); ok, buf = cv2.imencode(".png", img)
    if not ok: raise RuntimeError(f"PNG 编码失败: {path}")
    buf.tofile(str(path))
def extract_star_rgba(img_bgra: np.ndarray, *, expected_stars: int = 1) -> np.ndarray:
    bgr = img_bgra[:, :, :3].astype(np.float32); b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]; h, s, v = np.moveaxis(cv2.cvtColor(img_bgra[:, :, :3], cv2.COLOR_BGR2HSV), 2, 0).astype(np.float32)
    warm_diff = r - b; is_core = (v >= 232.0) & (r >= 240.0) & (g >= 212.0) & (warm_diff >= 20.0); is_gold_rim = (h >= 14.0) & (h <= 34.0) & (s >= 115.0) & (v >= 205.0) & (r >= 220.0) & (g >= 155.0) & (warm_diff >= 80.0)
    hard_mask = cv2.morphologyEx((is_core | is_gold_rim).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=1)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(hard_mask, connectivity=8); H_img, W_img = hard_mask.shape; keep_mask = np.zeros_like(hard_mask)
    if num_labels > 1:
        comps = sorted(((int(stats[l, cv2.CC_STAT_AREA]), l) for l in range(1, num_labels) if stats[l, cv2.CC_STAT_AREA] >= 16 and abs(float(centroids[l][1]) - H_img * 0.52) / max(1.0, float(H_img)) <= 0.36), reverse=True)
        for area, lbl in comps[: max(1, expected_stars)]:
            if area >= comps[0][0] * 0.35: keep_mask[labels == lbl] = 1
    ys_k, xs_k = np.where(keep_mask > 0)
    if len(xs_k) > 0:
        cy_star, ry_star, col_sum = float(ys_k.min() + ys_k.max()) * 0.5, max(6.0, float(ys_k.max() - ys_k.min()) * 0.52), keep_mask.sum(axis=0)
        if expected_stars == 1:
            centers_x, rx_star = [float(np.argmax(col_sum))], max(6.0, float(xs_k.max() - xs_k.min()) * 0.52)
        else:
            mid = len(col_sum) // 2; c_left, c_right = float(np.argmax(col_sum[:mid])), float(mid + np.argmax(col_sum[mid:]))
            centers_x, rx_star = [c_left, c_right], max(6.0, (c_right - c_left) * 0.54)
        yy, xx = np.mgrid[0:H_img, 0:W_img].astype(np.float32); astroid_gate = np.zeros((H_img, W_img), dtype=np.uint8)
        for cx_s in centers_x:
            astroid_gate[(np.abs(xx - cx_s) / rx_star) ** 0.72 + (np.abs(yy - cy_star) / ry_star) ** 0.72 <= 1.06] = 1
        keep_mask = (keep_mask & astroid_gate).astype(np.uint8)
    alpha_f = keep_mask.astype(np.float32); alpha_soft = cv2.GaussianBlur(alpha_f, (3, 3), 0.65)
    dilated_gate = cv2.dilate(keep_mask, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(np.float32)
    alpha_final = np.clip(np.maximum(alpha_f, alpha_soft * dilated_gate) * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha_final[alpha_final < 32] = 0; ys, xs = np.where(alpha_final > 0)
    if len(xs) == 0: raise RuntimeError("未能从参考图中提取到有效的金色星标区域")
    x1, x2, y1, y2 = max(0, int(xs.min()) - 1), min(W_img, int(xs.max()) + 2), max(0, int(ys.min()) - 1), min(H_img, int(ys.max()) + 2)
    out = np.zeros((y2 - y1, x2 - x1, 4), dtype=np.uint8); crop_a = alpha_final[y1:y2, x1:x2]
    out[:, :, :3] = np.where(crop_a[:, :, None] > 0, img_bgra[y1:y2, x1:x2, :3], 0)
    out[:, :, 3] = crop_a; return out
def _composite_rgba(dst: np.ndarray, src: np.ndarray, offset_x: int, offset_y: int) -> None:
    sh, sw, dh, dw = src.shape[0], src.shape[1], dst.shape[0], dst.shape[1]
    x1, y1, x2, y2 = max(0, offset_x), max(0, offset_y), min(dw, offset_x + sw), min(dh, offset_y + sh)
    if x2 <= x1 or y2 <= y1: return
    dst_roi, src_roi = dst[y1:y2, x1:x2], src[y1 - offset_y:y1 - offset_y + (y2 - y1), x1 - offset_x:x1 - offset_x + (x2 - x1)]
    use_src = src_roi[:, :, 3] > dst_roi[:, :, 3]
    dst_roi[:, :, :3] = np.where(use_src[:, :, None], src_roi[:, :, :3], np.maximum(dst_roi[:, :, :3], src_roi[:, :, :3]))
    dst_roi[:, :, 3] = np.maximum(dst_roi[:, :, 3], src_roi[:, :, 3]); dst_roi[:, :, :3] = np.where(dst_roi[:, :, 3:4] > 0, dst_roi[:, :, :3], 0)
def _measure_two_star_pitch(star2_rgba: np.ndarray) -> int:
    col_sum = (star2_rgba[:, :, 3] > 64).sum(axis=0); mid = len(col_sum) // 2
    return max(8, int(mid + np.argmax(col_sum[mid:])) - int(np.argmax(col_sum[:mid])))
def build_all_star_templates(star1_src: pathlib.Path, star2_src: pathlib.Path, out_dir: pathlib.Path = OUT_DIR) -> dict:
    star1, star2 = extract_star_rgba(imread_bgra(star1_src), expected_stars=1), extract_star_rgba(imread_bgra(star2_src), expected_stars=2)
    target_h = int(star2.shape[0])
    if star1.shape[0] != target_h:
        scale = target_h / float(star1.shape[0]); star1 = cv2.resize(star1, (max(8, int(round(star1.shape[1] * scale))), target_h), interpolation=cv2.INTER_AREA)
        star1[:, :, :3] = np.where(star1[:, :, 3:4] > 24, star1[:, :, :3], 0); star1[:, :, 3] = np.where(star1[:, :, 3] > 24, star1[:, :, 3], 0)
    pitch, (s1_h, s1_w), (s2_h, s2_w) = _measure_two_star_pitch(star2), star1.shape[:2], star2.shape[:2]
    w3 = s1_w + 2 * pitch; star3 = np.zeros((s1_h, w3, 4), dtype=np.uint8)
    for off in (0, pitch, 2 * pitch): _composite_rgba(star3, star1, off, 0)
    left = star2[:, : min(s2_w, pitch + 3), :].copy(); right = star2[:, max(0, s2_w - (pitch + 3)) :, :].copy()
    w4 = s2_w + 2 * pitch; star4 = np.zeros((s2_h, w4, 4), dtype=np.uint8)
    _composite_rgba(star4, left, 0, 0); _composite_rgba(star4, star2, pitch, 0); _composite_rgba(star4, right, w4 - right.shape[1], 0)
    out_dir.mkdir(parents=True, exist_ok=True); pairs = ((1, star1), (2, star2), (3, star3), (4, star4))
    for k, img in pairs: _write_png(out_dir / f"star_{k}.png", img)
    meta = {"schema_version": "1.0", "pitch_px": int(pitch), "pitch_over_height": round(pitch / float(max(1, target_h)), 4),
            "templates": {str(k): {"file": f"star_{k}.png", "width": int(img.shape[1]), "height": int(img.shape[0])} for k, img in pairs},
            "roi_band": {"y_min_ratio": 0.68, "y_max_ratio": 0.96, "x_min_ratio": 0.04, "x_max_ratio": 0.96, "expected_star_height_ratio": 0.145}}
    save_json(out_dir / "meta.json", meta); return meta
if __name__ == "__main__":
    if len(sys.argv) < 3: print("Usage: python tools/build_star_templates.py <star1_img> <star2_img>"); raise SystemExit(2)
    print(json.dumps(build_all_star_templates(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])), ensure_ascii=False, indent=2))
