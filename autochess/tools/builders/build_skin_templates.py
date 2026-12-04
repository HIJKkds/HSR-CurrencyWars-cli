# -*- coding: utf-8 -*-
"""角色皮肤半身立绘精配准与差分抠像模板生成器（商店大图 + 低阶头像）。"""
from __future__ import annotations
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import CAPTURES_DIR, DATA_DIR, PROJECT_ROOT, build_headers, ensure_paths, get_logger, http_get_bytes, imwrite_unicode, load_json, save_json
ensure_paths()
import cv2, numpy as np
YOLO_DIR = PROJECT_ROOT.parent / "YOLO"; GALLERY_DIR = YOLO_DIR / "deep_metric" / "gallery"
CHARS_DIR = GALLERY_DIR / "characters"; CHARS_LOW_DIR = GALLERY_DIR / "characters_low"; SKIN_CACHE_DIR = CAPTURES_DIR / "skin_assets"; SKIN_RESERVE_DIR = CAPTURES_DIR / "skin_reserve"
logger = get_logger("BuildSkinTemplates"); CANONICAL_SHOP_BOX = (19.5, 39.5, 351.0, 410.0); CANONICAL_LOW_BOX = (82.0, 38.0, 292.0, 280.0); CANONICAL_LOW_SIZE = (144, 166)
SKIN_SPECS = [
    {"role": "流萤", "key": "ly", "skin_name": "春日手信", "base_bust_url": "https://patchwiki.biligame.com/images/sr/5/52/rpu07i97b95ppq9vzq819evnp5idtmk.png", "target_bust_url": "https://patchwiki.biligame.com/images/sr/6/6f/25tddfev5q7ftm2eumk7ei8h9mvhp4t.png", "target_shop": "ly_v2.png", "target_low": "ly_v2.png"},
    {"role": "风堇", "key": "fj", "skin_name": "云边拾暖", "base_bust_url": "https://patchwiki.biligame.com/images/sr/c/c0/694g3jqer7jlxha64rqdzk4godad9wz.png", "target_bust_url": "https://patchwiki.biligame.com/images/sr/7/79/mxqearh4hyn4z0zfrd515zuels6cvy5.png", "target_shop": "fj_v2.png", "target_low": "fj_v2.png"},
    {"role": "火花", "key": "sparxie", "skin_name": "甜梦电波", "base_bust_url": "https://patchwiki.biligame.com/images/sr/4/44/d5rigkvtozl23deyi6mt4ho3dl7pqb4.png", "target_bust_url": "https://patchwiki.biligame.com/images/sr/8/8e/sb49ym7qy7bz4q1eerr4unvhsg5a6jc.png", "target_shop": "sparxie_v2.png", "target_low": "sparxie_v2.png", "synth_base_low": "sparxie.png"},
    {"role": "绯英", "key": "fy", "skin_name": "月待花时", "base_bust_url": "https://patchwiki.biligame.com/images/sr/4/42/mnle7n0cwoaxkbqvoggufnn466w8aqq.png", "target_bust_url": "https://patchwiki.biligame.com/images/sr/9/90/ooaf7w4zhtawtk53o4000r77pxej0iy.png", "target_shop": "fy_v2.png", "target_low": "fy_v2.png"},
    {"role": "星神★阿哈", "key": "aha1", "skin_name": "群星乐透(虚照/阿哈)", "base_bust_url": "https://patchwiki.biligame.com/images/sr/1/1b/fhgn54qmp2j22xqq2t6a7nxpth4hgz5.png", "target_bust_url": "https://patchwiki.biligame.com/images/sr/2/2c/ryiz4d2hdjeje87vuv54yswpwptbteg.png", "target_shop": "aha1_v2.png", "target_low": "aha1_v2.png"},
    {"role": "遐蝶", "key": "xd", "skin_name": "原皮补齐(现有xd.png已为幽梦翩跹皮肤)", "base_bust_url": "https://patchwiki.biligame.com/images/sr/c/cf/33fodym9nybz9iqwx9avp58mv0qd1lm.png", "target_bust_url": "https://patchwiki.biligame.com/images/sr/5/56/qkmuen2chl8p19rkh5yf9u4egbekmi7.png", "target_shop": "xd_v2.png", "target_low": "xd_v2.png", "synth_base_low": "xd.png"}]
RESERVE_SKINS = [{"role": "阮·梅", "folder": "ruanmei_skin", "skin_name": "雪绽梅笺", "bust_url": "https://patchwiki.biligame.com/images/sr/b/be/duylt083vg6585de4l7qbuigyvt8sdm.png", "avatar_url": "https://patchwiki.biligame.com/images/sr/4/45/r2hf7qiusjgbz9vpak90353b729iv5a.png"}]
def _download_rgba(url, cache_path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arr = cv2.imdecode(np.fromfile(str(cache_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED) if cache_path.exists() and cache_path.stat().st_size > 1000 else None
    if arr is not None and arr.size > 0: return arr
    try: raw = http_get_bytes(url, timeout=25, retries=1, headers=build_headers(referer="https://wiki.biligame.com/")); arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception as exc: logger.warning("下载失败 %s: %s", url, exc); return None
    if arr is not None and arr.size > 0: cache_path.write_bytes(raw); return arr
    return None
def _imread_bgr(path): return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR) if path.exists() else None
def _sample_initial_bg(card_bgr):
    h, w = card_bgr.shape[:2]
    return np.median(np.vstack([card_bgr[int(h * 0.04):int(h * 0.18), int(w * 0.03):int(w * 0.11)].reshape(-1, 3), card_bgr[int(h * 0.04):int(h * 0.12), int(w * 0.65):int(w * 0.77)].reshape(-1, 3)]), axis=0).astype(np.float32)
def _render_bust_to_canvas(bust_rgba, out_w, out_h, scale, tx, ty, bg_layer):
    warped = cv2.warpAffine(bust_rgba, np.array([[scale, 0.0, -tx], [0.0, scale, -ty]], dtype=np.float32), (out_w, out_h), flags=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    alpha, fg = (warped[:, :, 3:4].astype(np.float32) / 255.0, warped[:, :, :3].astype(np.float32)) if (warped.ndim == 3 and warped.shape[2] == 4) else (np.ones((out_h, out_w, 1), dtype=np.float32), warped[:, :, :3].astype(np.float32))
    return fg * alpha + bg_layer.astype(np.float32) * (1.0 - alpha), alpha
def _align_bust_to_card(card_bgr, orig_bust_rgba, patch_box_frac, scale_range):
    ch, cw = card_bgr.shape[:2]; bg = _sample_initial_bg(card_bgr)
    rgba = orig_bust_rgba if (orig_bust_rgba.ndim == 3 and orig_bust_rgba.shape[2] == 4) else cv2.cvtColor(orig_bust_rgba, cv2.COLOR_BGR2BGRA)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0; bust_bgr = (rgba[:, :, :3].astype(np.float32) * a + bg * (1.0 - a)).astype(np.uint8)
    bh, bw = bust_bgr.shape[:2]; y0f, y1f, x0f, x1f = patch_box_frac
    py0, py1 = int(ch * y0f), int(ch * y1f); px0, px1 = int(cw * x0f), int(cw * x1f); patch = card_bgr[py0:py1, px0:px1]; ph, pw = patch.shape[:2]
    def _search(scales):
        best = (-1.0, 1.0, 0.0, 0.0); pad = 96
        for s in scales:
            if (nw := int(round(bw * s))) <= pw + 4 or (nh := int(round(bh * s))) <= ph + 4: continue
            rs = cv2.resize(bust_bgr, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
            canvas = np.full((nh + 2 * pad, nw + 2 * pad, 3), bg.astype(np.uint8), dtype=np.uint8); canvas[pad:pad + nh, pad:pad + nw] = rs
            res = cv2.matchTemplate(canvas, patch, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best[0]: best = (float(mv), float(s), float((ml[0] - pad) - px0), float((ml[1] - pad) - py0))
        return best
    coarse = _search(np.linspace(scale_range[0], scale_range[1], 56)); s0 = coarse[1]
    fine = _search(np.linspace(max(0.25, s0 - 0.045), s0 + 0.045, 37))
    return fine if fine[0] >= coarse[0] else coarse
def _build_bg_layer(card_bgr, orig_alpha, top_limit_y):
    ch, cw = card_bgr.shape[:2]; valid = (orig_alpha[:, :, 0] < 0.03)
    valid[:4, :] = False; valid[top_limit_y:, :] = False; valid[:, :4] = False; valid[:, -4:] = False; valid[: int(ch * 0.28), int(cw * 0.76):] = False
    if int(valid.sum()) < 80: return np.broadcast_to(_sample_initial_bg(card_bgr).reshape(1, 1, 3), (ch, cw, 3)).copy()
    global_med = np.median(card_bgr[valid].reshape(-1, 3), axis=0).astype(np.float32); row_colors = np.tile(global_med, (ch, 1)); sampled_rows = []
    for y in range(4, top_limit_y):
        if (xs := np.where(valid[y])[0]).size >= 18 and float(np.linalg.norm((c_row := np.median(card_bgr[y, xs], axis=0).astype(np.float32)) - global_med)) < 28.0: row_colors[y] = c_row; sampled_rows.append(y)
    if sampled_rows:
        all_y = np.arange(ch, dtype=np.float32); sr_arr = np.array(sampled_rows, dtype=np.float32)
        for ch_i in range(3): row_colors[:, ch_i] = np.interp(all_y, sr_arr, row_colors[sampled_rows, ch_i])
        row_colors = cv2.GaussianBlur(row_colors.reshape(ch, 1, 3), (1, 31), 0).reshape(ch, 3)
    return np.broadcast_to(row_colors[:, None, :], (ch, cw, 3)).copy()
def _detect_bond_geometry(card_bgr):
    ch, cw = card_bgr.shape[:2]; ys = np.arange(ch)
    dark_y = np.where((ys >= int(ch * 0.42)) & (ys <= int(ch * 0.88)) & (np.percentile(card_bgr[:, int(cw * 0.04):int(cw * 0.175)].mean(axis=2), 25, axis=1) < 20.0))[0]
    bond_top, bond_bot = (int(dark_y[0]), int(dark_y[-1])) if dark_y.size >= 25 else (int(round(ch * 0.585)), int(round(ch * 0.825)))
    x_lo, x_hi = int(cw * 0.175), int(cw * 0.215)
    black_cols = np.where(np.percentile(card_bgr[bond_top + 4:bond_bot - 4, x_lo:x_hi].mean(axis=2), 25, axis=0) < 20.0)[0]
    icon_x_end = x_lo + int(black_cols[-1]) + 1 if black_cols.size > 0 else int(round(cw * 0.193))
    return bond_top, bond_bot, int(np.clip(icon_x_end, int(cw * 0.182), int(cw * 0.205)))
def _extract_top_right_badge_mask(card_bgr, max_y_frac=0.225, min_x_frac=0.785):
    ch, cw = card_bgr.shape[:2]; y1 = int(round(ch * max_y_frac)); x0 = int(round(cw * min_x_frac))
    roi = card_bgr[:y1, x0:cw]; rh, rw = roi.shape[:2]; gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark_u8 = cv2.morphologyEx(((gray < 52) & ((roi.max(axis=2).astype(np.int16) - roi.min(axis=2).astype(np.int16)) < 32)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(dark_u8, connectivity=4)
    hits = [(sy, sx) for sy in range(2, min(14, rh)) for sx in range(rw - 2, max(0, rw - 14), -1) if labels[sy, sx] > 0]
    target_lbl = int(labels[hits[0]]) if hits else 0
    badge_roi = (labels == target_lbl).astype(np.uint8) if target_lbl > 0 else np.zeros((rh, rw), dtype=np.uint8)
    contours, _ = cv2.findContours(badge_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = badge_roi.copy()
    if contours: filled = np.zeros_like(badge_roi); cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, thickness=-1)
    mask_full = np.zeros((ch, cw), dtype=np.float32); soft = cv2.GaussianBlur(filled.astype(np.float32), (3, 3), 0.5)
    soft[cv2.erode(filled, np.ones((3, 3), np.uint8)) > 0] = 1.0; soft[filled == 0] = 0.0; mask_full[:y1, x0:cw] = soft
    return mask_full[:, :, None]
def synthesize_shop_card(base_card_bgr, orig_bust_rgba, target_bust_rgba, role_label=""):
    ch, cw = base_card_bgr.shape[:2]
    ncc, scale, tx, ty = _align_bust_to_card(base_card_bgr, orig_bust_rgba, patch_box_frac=(0.05, 0.44, 0.05, 0.76), scale_range=(0.75, 1.35))
    if ncc < 0.80: bx0, by0, bx1, by1 = CANONICAL_SHOP_BOX; scale = cw / (bx1 - bx0); tx = bx0 * scale; ty = by0 * scale; logger.warning("%s 商店卡配准 NCC=%.3f 偏低，回退标准裁剪框", role_label, ncc)
    bond_top, bond_bot, icon_x_end = _detect_bond_geometry(base_card_bgr); name_bar_top = min(ch - 1, bond_bot + 2)
    init_bg = np.broadcast_to(_sample_initial_bg(base_card_bgr).reshape(1, 1, 3), (ch, cw, 3)).copy(); _, orig_alpha = _render_bust_to_canvas(orig_bust_rgba, cw, ch, scale, tx, ty, init_bg); bg_layer = _build_bg_layer(base_card_bgr, orig_alpha, top_limit_y=bond_top)
    orig_aligned, _ = _render_bust_to_canvas(orig_bust_rgba, cw, ch, scale, tx, ty, bg_layer); skin_aligned, _ = _render_bust_to_canvas(target_bust_rgba, cw, ch, scale, tx, ty, bg_layer)
    out = skin_aligned.copy(); base_f = base_card_bgr.astype(np.float32); roi_r = base_f[bond_top + 4:bond_bot - 4, int(cw * 0.62):int(cw * 0.96)]; roi_o = orig_aligned[bond_top + 4:bond_bot - 4, int(cw * 0.62):int(cw * 0.96)]
    valid_dark = (roi_o.mean(axis=2) > 42.0) & (roi_r.mean(axis=2) < 120.0); keep_ratio = float(np.clip(float(np.median(roi_r[valid_dark] / np.maximum(roi_o[valid_dark], 1.0))), 0.17, 0.29)) if int(valid_dark.sum()) > 80 else 0.23
    b_y0, b_y1 = bond_top, bond_bot + 1; t_x0, t_x1 = icon_x_end, cw - 3
    base_text_roi = base_f[b_y0:b_y1, t_x0:t_x1]; orig_text_roi = orig_aligned[b_y0:b_y1, t_x0:t_x1]; skin_text_roi = skin_aligned[b_y0:b_y1, t_x0:t_x1]
    dark_orig = keep_ratio * orig_text_roi; dark_skin = keep_ratio * skin_text_roi; diff = np.maximum(0.0, base_text_roi - dark_orig); min_diff = diff.min(axis=2); base_gray = base_text_roi.mean(axis=2); chroma = base_text_roi.max(axis=2) - base_text_roi.min(axis=2)
    text_seed = ((min_diff > 72.0) & (base_gray > 105.0) & (chroma < 52.0)).astype(np.uint8); text_zone = cv2.dilate(text_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    denom = np.maximum(255.0 - dark_orig.mean(axis=2), 80.0); alpha_raw = np.clip(min_diff / denom, 0.0, 1.0); alpha_text = np.where((text_zone > 0) & (chroma < 68.0) & (alpha_raw > 0.04), alpha_raw, 0.0)
    row_med_diff = np.median(min_diff[:, int((t_x1 - t_x0) * 0.25):int((t_x1 - t_x0) * 0.92)], axis=1)
    for ry in np.where(row_med_diff > 14.0)[0]: alpha_text[ry, :] = np.maximum(alpha_text[ry, :], float(np.clip(row_med_diff[ry] / 170.0, 0.14, 0.28)))
    a3 = alpha_text[:, :, None]; out[b_y0:b_y1, t_x0:t_x1] = a3 * 255.0 + (1.0 - a3) * dark_skin
    icon_base = base_f[b_y0:b_y1, 3:icon_x_end]; icon_skin = skin_aligned[b_y0:b_y1, 3:icon_x_end]; alpha_icon = np.where((icon_base.max(axis=2) - icon_base.min(axis=2)) < 45.0, np.clip((icon_base.mean(axis=2) - 16.0) / (248.0 - 16.0), 0.0, 1.0), 0.0); ai3 = alpha_icon[:, :, None]
    out[b_y0:b_y1, 3:icon_x_end] = ai3 * 255.0 + (1.0 - ai3) * (0.04 * icon_skin); out[name_bar_top:, :] = base_f[name_bar_top:, :]
    badge_mask = _extract_top_right_badge_mask(base_card_bgr, max_y_frac=0.225, min_x_frac=0.785); out = badge_mask * base_f + (1.0 - badge_mask) * out; out[:3, :] = base_f[:3, :]; out[:, :3] = base_f[:, :3]; out[:, -3:] = base_f[:, -3:]
    meta = {"ncc": round(ncc, 4), "scale": round(scale, 4), "bust_box": [round(tx / scale, 1), round(ty / scale, 1), round((tx + cw) / scale, 1), round((ty + ch) / scale, 1)], "bond_y": [bond_top, bond_bot], "icon_x_end": icon_x_end, "keep_ratio": round(keep_ratio, 3)}
    return np.clip(out, 0, 255).astype(np.uint8), meta
def synthesize_low_card(base_low_bgr, base_shop_bgr, orig_bust_rgba, target_bust_rgba, role_label=""):
    use_real_low = False; ncc = 0.0; scale = 1.0; tx = 0.0; ty = 0.0
    if base_low_bgr is not None: ncc, scale, tx, ty = _align_bust_to_card(base_low_bgr, orig_bust_rgba, patch_box_frac=(0.10, 0.68, 0.08, 0.70), scale_range=(0.45, 1.15)); use_real_low = ncc >= 0.85
    if use_real_low and base_low_bgr is not None: lh, lw = base_low_bgr.shape[:2]; init_bg = np.broadcast_to(_sample_initial_bg(base_low_bgr).reshape(1, 1, 3), (lh, lw, 3)).copy(); _, orig_alpha = _render_bust_to_canvas(orig_bust_rgba, lw, lh, scale, tx, ty, init_bg); bg_layer = _build_bg_layer(base_low_bgr, orig_alpha, top_limit_y=int(lh * 0.88))
    else: lw, lh = CANONICAL_LOW_SIZE; bx0, by0, bx1, by1 = CANONICAL_LOW_BOX; scale = lw / (bx1 - bx0); tx = bx0 * scale; ty = by0 * scale; bg_layer = np.broadcast_to(_sample_initial_bg(base_shop_bgr).reshape(1, 1, 3), (lh, lw, 3)).copy()
    skin_comp, _ = _render_bust_to_canvas(target_bust_rgba, lw, lh, scale, tx, ty, bg_layer); out = skin_comp.copy()
    if use_real_low and base_low_bgr is not None:
        base_f = base_low_bgr.astype(np.float32); badge_mask = _extract_top_right_badge_mask(base_low_bgr, max_y_frac=0.32, min_x_frac=0.68); out = badge_mask * base_f + (1.0 - badge_mask) * out
        y_scan0, y_scan1 = int(round(lh * 0.88)), int(round(lh * 0.96)); row_med = np.median(base_low_bgr[y_scan0:y_scan1, int(lw * 0.15):int(lw * 0.85)].mean(axis=2), axis=1); sep = np.where(row_med < 32.0)[0]
        bar_y = y_scan0 + int(sep[-1]) if sep.size > 0 else int(round(lh * 0.925)); out[bar_y:, :] = base_f[bar_y:, :]; out[:2, :] = base_f[:2, :]; out[:, :2] = base_f[:, :2]; out[:, -2:] = base_f[:, -2:]
    else:
        sh, sw = base_shop_bgr.shape[:2]; shop_badge_mask = _extract_top_right_badge_mask(base_shop_bgr, max_y_frac=0.225, min_x_frac=0.785); ys_b, xs_b = np.where(shop_badge_mask[:, :, 0] > 0.5)
        if ys_b.size > 20:
            by_max = int(ys_b.max()) + 1; bx_min = int(xs_b.min()); crop_b = base_shop_bgr[:by_max, bx_min:sw]; crop_m = shop_badge_mask[:by_max, bx_min:sw]
            target_bw = int(round(lw * 0.285)); target_bh = int(round(target_bw * (crop_b.shape[0] / max(1, crop_b.shape[1]))))
            rb = cv2.resize(crop_b, (target_bw, target_bh), interpolation=cv2.INTER_AREA).astype(np.float32); rm = cv2.resize(crop_m, (target_bw, target_bh), interpolation=cv2.INTER_AREA)[:, :, None]
            out[:target_bh, lw - target_bw:] = rm * rb + (1.0 - rm) * out[:target_bh, lw - target_bw:]
        rarity_col = np.median(base_shop_bgr[int(sh * 0.87):int(sh * 0.96), int(sw * 0.35):int(sw * 0.58)].reshape(-1, 3), axis=0).astype(np.float32)
        bar_y = int(round(lh * 0.905)); out[bar_y:bar_y + 2, :] = 18.0; out[bar_y + 2:lh - 2, 2:lw - 2] = rarity_col; out[:2, :] = 18.0; out[-2:, :] = 18.0; out[:, :2] = 18.0; out[:, -2:] = 18.0
    meta = {"mode": "aligned_real_low" if use_real_low else "canonical_box", "ncc": round(ncc, 4), "size": [lw, lh], "bust_box": [round(tx / scale, 1), round(ty / scale, 1), round((tx + lw) / scale, 1), round((ty + lh) / scale, 1)]}
    return np.clip(out, 0, 255).astype(np.uint8), meta
def sync_xuzhao_alias():
    for p in (DATA_DIR / "character_alias.json", GALLERY_DIR / "character_alias.json"):
        if p.exists(): d = load_json(p, {}); d["虚照"] = "星神★阿哈"; d["xz"] = "星神★阿哈"; save_json(p, d, indent=2)
    logger.info("已同步别名: 虚照 / xz -> 星神★阿哈")
def build_all():
    sync_xuzhao_alias(); generated_shop = {}; generated_low = {}; failed = []; align_cache = SKIN_CACHE_DIR / "orig_align"; align_cache.mkdir(parents=True, exist_ok=True)
    for spec in SKIN_SPECS:
        role = spec["role"]; key = spec["key"]; base_shop_path = CHARS_DIR / f"{key}.png"
        base_shop = _imread_bgr(base_shop_path); base_low = None if spec.get("synth_base_low") == f"{key}.png" else _imread_bgr(CHARS_LOW_DIR / f"{key}.png")
        if base_shop is None: failed.append(f"{role}({key}): missing {base_shop_path}"); continue
        orig_bust = _download_rgba(spec["base_bust_url"], align_cache / f"{key}_orig_376x512.png"); target_bust = _download_rgba(spec["target_bust_url"], SKIN_CACHE_DIR / f"{key}_bust.png")
        if orig_bust is None or target_bust is None: failed.append(f"{role}({key}): bust download failed"); continue
        if spec.get("target_shop"): shop_img, shop_meta = synthesize_shop_card(base_shop, orig_bust, target_bust, role_label=role); dst_shop = CHARS_DIR / spec["target_shop"]; imwrite_unicode(dst_shop, shop_img) and (generated_shop.__setitem__(spec["target_shop"], shop_meta), logger.info("生成商店皮肤/补齐卡: %s (%s) %s", dst_shop.name, role, shop_meta))
        if spec.get("target_low"): low_img, low_meta = synthesize_low_card(base_low, base_shop, orig_bust, target_bust, role_label=role); dst_low = CHARS_LOW_DIR / spec["target_low"]; imwrite_unicode(dst_low, low_img) and (generated_low.__setitem__(spec["target_low"], low_meta), logger.info("生成低阶皮肤/补齐头像: %s (%s) %s", dst_low.name, role, low_meta))
        if spec.get("synth_base_low"): base_low_img, base_low_meta = synthesize_low_card(None, base_shop, orig_bust, orig_bust, role_label=f"{role}-base"); dst_base_low = CHARS_LOW_DIR / spec["synth_base_low"]; imwrite_unicode(dst_base_low, base_low_img) and (generated_low.__setitem__(spec["synth_base_low"], base_low_meta), logger.info("补齐基准低阶头像: %s (%s) %s", dst_base_low.name, role, base_low_meta))
    reserved = []
    for rspec in RESERVE_SKINS:
        rdir = SKIN_RESERVE_DIR / rspec["folder"]
        if _download_rgba(rspec["bust_url"], rdir / "bust.png") is not None or _download_rgba(rspec["avatar_url"], rdir / "avatar.png") is not None: reserved.append(f"{rspec['role']}({rspec['skin_name']})")
    from deep_metric.metric_engine import DeepMetricEngine
    engine = DeepMetricEngine(); engine.refresh_gallery(force=True)
    summary = {"generated_shop_templates": generated_shop, "generated_low_templates": generated_low, "reserved_non_s2_skins": reserved, "failed": failed, "gallery_total_templates": len(engine.gallery.labels)}; logger.info("方案 A (精配准+差分蒙版) 汇总: %s", json.dumps(summary, ensure_ascii=False)); return summary
if __name__ == "__main__":
    res = build_all(); print(json.dumps(res, ensure_ascii=False, indent=2)); res["failed"] and sys.exit(1)
