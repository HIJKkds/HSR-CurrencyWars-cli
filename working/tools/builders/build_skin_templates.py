# -*- coding: utf-8 -*-
"""
tools/builders/build_skin_templates.py - 方案 A（精配准 + 差分蒙版版）

核心原理：
  1. 实测所有官方 376×512 半身立绘（角色一览-*.png / 时装一览-*.png）与游戏实拍卡面
     （characters/*.png 与 characters_low/*.png）之间存在严格一致的缩放与裁剪比例
     （商店卡 NCC=0.975~0.994，低阶头像 NCC=0.934~0.991）：
       - 先将角色原皮 376×512 立绘与现有实拍模板做多尺度 NCC 配准，得到该卡像素级精确的
         `(scale, tx, ty)`；
       - 按同一 `(scale, tx, ty)`（或跨角色标定的标准低阶裁剪框）裁剪皮肤 376×512 立绘，
         得到商店大图与低阶头像的纯净皮肤底图。
  2. 商店大图的半透明羁绊文字蒙版采用「对齐原图差分抠像 + 滞后阈值文字种子」：
       - 利用像素级对齐的原皮立绘 `orig_aligned` 标定羁绊栏暗色玻璃透明度 `alpha_dark ≈ 0.77`；
       - 计算 `base_card - (1 - alpha_dark) * orig_aligned` 的无色差高亮残差，通过滞后阈值
         （核心文字种子 + 2px 抗锯齿邻域 + 水平分隔线检测）无损提取抗锯齿白字、白羁绊图标与行分隔线；
       - 合成到新皮肤底图上，使新皮肤服装/发丝自然透出半透明羁绊栏，零横切接缝、零原皮残留。
  3. 右上角前后排站位标采用连通域多边形精确抠取，严格剔除「试用」红标与额外矩形边角；
     底部不透明角色名/费用栏完整保留。
  4. 同步「虚照 / xz -> 星神★阿哈」别名，缓存非 S2 池皮肤（阮·梅·雪绽梅笺）至备用目录，
     并强制重建 DINOv2 特征与 HSV 色彩直方图缓存。
"""
from __future__ import annotations

import json
import logging
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
YOLO_DIR = WORKSPACE_ROOT / "YOLO"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if YOLO_DIR.exists() and str(YOLO_DIR) not in sys.path:
    sys.path.append(str(YOLO_DIR))

DATA_DIR = PROJECT_ROOT / "data"
CAPTURES_DIR = PROJECT_ROOT / "captures"
GALLERY_DIR = YOLO_DIR / "deep_metric" / "gallery"
CHARS_DIR = GALLERY_DIR / "characters"
CHARS_LOW_DIR = GALLERY_DIR / "characters_low"
SKIN_CACHE_DIR = CAPTURES_DIR / "skin_assets"
SKIN_RESERVE_DIR = CAPTURES_DIR / "skin_reserve"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BuildSkinTemplates")

# 跨角色多尺度实测标定的 376×512 通用裁剪框（当某卡无直拍对齐参考时作为兜底）
# 商店卡实测均值: x=[19.5..351.0], y=[39.5..410.0] (w=331.5, h=370.5)
CANONICAL_SHOP_BOX = (19.5, 39.5, 351.0, 410.0)
# 棋盘/备战席低阶卡实测均值 (ly/fy/aha1): x=[82.0..292.0], y=[38.0..280.0] (w=210.0, h=242.0)
CANONICAL_LOW_BOX = (82.0, 38.0, 292.0, 280.0)
CANONICAL_LOW_SIZE = (144, 166)  # (W, H)

# 每个 S2 皮肤角色都同时配置:
#   - base_bust_url: 与现有 gallery/characters/<key>.png 对应的 376×512 官方立绘（用于精确配准与差分蒙版）
#   - target_bust_url: 需要合成的新版本 376×512 官方立绘（对 xd 而言现有 xd.png 是皮肤，目标为原皮）
SKIN_SPECS: List[Dict[str, Any]] = [
    {
        "role": "流萤",
        "key": "ly",
        "skin_name": "春日手信",
        "base_bust_url": "https://patchwiki.biligame.com/images/sr/5/52/rpu07i97b95ppq9vzq819evnp5idtmk.png",
        "target_bust_url": "https://patchwiki.biligame.com/images/sr/6/6f/25tddfev5q7ftm2eumk7ei8h9mvhp4t.png",
        "target_shop": "ly_v2.png",
        "target_low": "ly_v2.png",
    },
    {
        "role": "风堇",
        "key": "fj",
        "skin_name": "云边拾暖",
        "base_bust_url": "https://patchwiki.biligame.com/images/sr/c/c0/694g3jqer7jlxha64rqdzk4godad9wz.png",
        "target_bust_url": "https://patchwiki.biligame.com/images/sr/7/79/mxqearh4hyn4z0zfrd515zuels6cvy5.png",
        "target_shop": "fj_v2.png",
        "target_low": "fj_v2.png",
    },
    {
        "role": "火花",
        "key": "sparxie",
        "skin_name": "甜梦电波",
        "base_bust_url": "https://patchwiki.biligame.com/images/sr/4/44/d5rigkvtozl23deyi6mt4ho3dl7pqb4.png",
        "target_bust_url": "https://patchwiki.biligame.com/images/sr/8/8e/sb49ym7qy7bz4q1eerr4unvhsg5a6jc.png",
        "target_shop": "sparxie_v2.png",
        "target_low": "sparxie_v2.png",
        "synth_base_low": "sparxie.png",  # 用原皮 376×512 精裁补齐缺失的原皮低阶头像
    },
    {
        "role": "绯英",
        "key": "fy",
        "skin_name": "月待花时",
        "base_bust_url": "https://patchwiki.biligame.com/images/sr/4/42/mnle7n0cwoaxkbqvoggufnn466w8aqq.png",
        "target_bust_url": "https://patchwiki.biligame.com/images/sr/9/90/ooaf7w4zhtawtk53o4000r77pxej0iy.png",
        "target_shop": "fy_v2.png",
        "target_low": "fy_v2.png",
    },
    {
        "role": "星神★阿哈",
        "key": "aha1",
        "skin_name": "群星乐透(虚照/阿哈)",
        "base_bust_url": "https://patchwiki.biligame.com/images/sr/1/1b/fhgn54qmp2j22xqq2t6a7nxpth4hgz5.png",
        "target_bust_url": "https://patchwiki.biligame.com/images/sr/2/2c/ryiz4d2hdjeje87vuv54yswpwptbteg.png",
        "target_shop": "aha1_v2.png",
        "target_low": "aha1_v2.png",
    },
    {
        "role": "遐蝶",
        "key": "xd",
        "skin_name": "原皮补齐(现有xd.png已为幽梦翩跹皮肤)",
        "base_bust_url": "https://patchwiki.biligame.com/images/sr/c/cf/33fodym9nybz9iqwx9avp58mv0qd1lm.png",
        "target_bust_url": "https://patchwiki.biligame.com/images/sr/5/56/qkmuen2chl8p19rkh5yf9u4egbekmi7.png",
        "target_shop": "xd_v2.png",
        "target_low": "xd_v2.png",       # 原皮低阶头像
        "synth_base_low": "xd.png",      # 皮肤版低阶头像 (幽梦翩跹)
    },
]

RESERVE_SKINS = [
    {
        "role": "阮·梅",
        "folder": "ruanmei_skin",
        "skin_name": "雪绽梅笺",
        "bust_url": "https://patchwiki.biligame.com/images/sr/b/be/duylt083vg6585de4l7qbuigyvt8sdm.png",
        "avatar_url": "https://patchwiki.biligame.com/images/sr/4/45/r2hf7qiusjgbz9vpak90353b729iv5a.png",
    }
]


def _download_rgba(url: str, cache_path: Path) -> Optional[np.ndarray]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 1000:
        arr = cv2.imdecode(np.fromfile(str(cache_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None and arr.size > 0:
            return arr
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://wiki.biligame.com/"},
        )
        raw = urllib.request.urlopen(req, timeout=25).read()
        arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None and arr.size > 0:
            cache_path.write_bytes(raw)
            return arr
    except Exception as exc:
        logger.warning("下载失败 %s: %s", url, exc)
    return None


def _imread_bgr(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def _imwrite_png(path: Path, img: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return False
    path.write_bytes(bytes(buf))
    return True


def _sample_initial_bg(card_bgr: np.ndarray) -> np.ndarray:
    """从卡面左上纯净边角初采稀有度底色。"""
    h, w = card_bgr.shape[:2]
    patches = [
        card_bgr[int(h * 0.04) : int(h * 0.18), int(w * 0.03) : int(w * 0.11)].reshape(-1, 3),
        card_bgr[int(h * 0.04) : int(h * 0.12), int(w * 0.65) : int(w * 0.77)].reshape(-1, 3),
    ]
    return np.median(np.vstack(patches), axis=0).astype(np.float32)


def _render_bust_to_canvas(
    bust_rgba: np.ndarray,
    out_w: int,
    out_h: int,
    scale: float,
    tx: float,
    ty: float,
    bg_layer: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """按标定好的 (scale, tx, ty) 将 376×512 RGBA 立绘精确投影到目标画布 (out_h, out_w)。

    返回 (composited_bgr_float32, alpha_map_float32[H,W,1])。
    """
    # 仿射矩阵把 bust 坐标 (u, v) 映射到画布坐标 (x, y) = (u * scale - tx, v * scale - ty)
    M = np.array([[scale, 0.0, -tx], [0.0, scale, -ty]], dtype=np.float32)
    warped = cv2.warpAffine(
        bust_rgba,
        M,
        (out_w, out_h),
        flags=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    if warped.ndim == 3 and warped.shape[2] == 4:
        alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
        fg = warped[:, :, :3].astype(np.float32)
    else:
        alpha = np.ones((out_h, out_w, 1), dtype=np.float32)
        fg = warped[:, :, :3].astype(np.float32)
    comp = fg * alpha + bg_layer.astype(np.float32) * (1.0 - alpha)
    return comp, alpha


def _align_bust_to_card(
    card_bgr: np.ndarray,
    orig_bust_rgba: np.ndarray,
    patch_box_frac: Tuple[float, float, float, float],
    scale_range: Tuple[float, float],
) -> Tuple[float, float, float, float]:
    """多尺度 NCC 模板匹配，找到 orig_bust_rgba 对应 card_bgr 的精确 (ncc, scale, tx, ty)。"""
    ch, cw = card_bgr.shape[:2]
    bg = _sample_initial_bg(card_bgr)
    if orig_bust_rgba.ndim == 3 and orig_bust_rgba.shape[2] == 4:
        a = orig_bust_rgba[:, :, 3:4].astype(np.float32) / 255.0
        bust_bgr = (orig_bust_rgba[:, :, :3].astype(np.float32) * a + bg * (1.0 - a)).astype(np.uint8)
    else:
        bust_bgr = orig_bust_rgba[:, :, :3].copy()
    bh, bw = bust_bgr.shape[:2]

    y0f, y1f, x0f, x1f = patch_box_frac
    py0, py1 = int(ch * y0f), int(ch * y1f)
    px0, px1 = int(cw * x0f), int(cw * x1f)
    patch = card_bgr[py0:py1, px0:px1]
    ph, pw = patch.shape[:2]

    def _search(scales: np.ndarray) -> Tuple[float, float, float, float]:
        best = (-1.0, 1.0, 0.0, 0.0)
        pad = 96
        for s in scales:
            nw, nh = int(round(bw * s)), int(round(bh * s))
            if nw <= pw + 4 or nh <= ph + 4:
                continue
            rs = cv2.resize(bust_bgr, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
            canvas = np.full((nh + 2 * pad, nw + 2 * pad, 3), bg.astype(np.uint8), dtype=np.uint8)
            canvas[pad : pad + nh, pad : pad + nw] = rs
            res = cv2.matchTemplate(canvas, patch, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best[0]:
                tx = float((ml[0] - pad) - px0)
                ty = float((ml[1] - pad) - py0)
                best = (float(mv), float(s), tx, ty)
        return best

    coarse = _search(np.linspace(scale_range[0], scale_range[1], 56))
    s0 = coarse[1]
    fine = _search(np.linspace(max(0.25, s0 - 0.045), s0 + 0.045, 37))
    return fine if fine[0] >= coarse[0] else coarse


def _build_bg_layer(card_bgr: np.ndarray, orig_alpha: np.ndarray, top_limit_y: int) -> np.ndarray:
    """利用原立绘透明区域采样真实卡面稀有度背景色与柔和纵向渐变。"""
    ch, cw = card_bgr.shape[:2]
    # 排除最外圈 4px 边框与右上角站位标区域
    valid = (orig_alpha[:, :, 0] < 0.03)
    valid[:4, :] = False
    valid[top_limit_y:, :] = False
    valid[:, :4] = False
    valid[:, -4:] = False
    valid[: int(ch * 0.28), int(cw * 0.76) :] = False

    if int(valid.sum()) < 80:
        c = _sample_initial_bg(card_bgr)
        return np.broadcast_to(c.reshape(1, 1, 3), (ch, cw, 3)).copy()

    # 仅取最纯净的中位数色值（避免卡片边缘漏光与高饱和角色溢出）
    global_med = np.median(card_bgr[valid].reshape(-1, 3), axis=0).astype(np.float32)

    # 构造平滑的纵向 1D 渐变，仅在足够多透明像素的行采样，随后做高斯平滑
    row_colors = np.tile(global_med, (ch, 1))
    sampled_rows = []
    for y in range(4, top_limit_y):
        xs = np.where(valid[y])[0]
        if xs.size >= 18:
            c_row = np.median(card_bgr[y, xs], axis=0).astype(np.float32)
            # 过滤偏离主底色过远的行（如特效光晕）
            if float(np.linalg.norm(c_row - global_med)) < 28.0:
                row_colors[y] = c_row
                sampled_rows.append(y)
    if sampled_rows:
        y_first, y_last = sampled_rows[0], sampled_rows[-1]
        # 线性插值空洞并向外平延
        all_y = np.arange(ch, dtype=np.float32)
        sr_arr = np.array(sampled_rows, dtype=np.float32)
        for ch_i in range(3):
            row_colors[:, ch_i] = np.interp(all_y, sr_arr, row_colors[sampled_rows, ch_i])
        row_colors = cv2.GaussianBlur(row_colors.reshape(ch, 1, 3), (1, 31), 0).reshape(ch, 3)

    return np.broadcast_to(row_colors[:, None, :], (ch, cw, 3)).copy()


def _detect_bond_geometry(card_bgr: np.ndarray) -> Tuple[int, int, int]:
    """检测商店卡羁绊栏精确纵坐标范围 [bond_top, bond_bot] 以及左黑图标盒右边界 icon_x_end。"""
    ch, cw = card_bgr.shape[:2]
    # 左侧羁绊图标盒 x ∈ [0.04, 0.175]：底色极黑 (<18)，白图标 > 200
    col_icon = card_bgr[:, int(cw * 0.04) : int(cw * 0.175)].mean(axis=2)
    p25 = np.percentile(col_icon, 25, axis=1)
    ys = np.arange(ch)
    dark_y = np.where((ys >= int(ch * 0.42)) & (ys <= int(ch * 0.88)) & (p25 < 20.0))[0]
    if dark_y.size >= 25:
        bond_top = int(dark_y[0])
        bond_bot = int(dark_y[-1])
    else:
        bond_top = int(round(ch * 0.585))
        bond_bot = int(round(ch * 0.825))

    # 图标盒与右侧半透明文字栏的交界在 x ∈ [0.180, 0.205] 之间；精确查找 1px 亮度跳变
    x_lo, x_hi = int(cw * 0.175), int(cw * 0.215)
    band = card_bgr[bond_top + 4 : bond_bot - 4, x_lo:x_hi].mean(axis=2)
    col_med = np.percentile(band, 25, axis=0)
    # 最后一个仍属于黑盒 (< 20) 的列
    black_cols = np.where(col_med < 20.0)[0]
    if black_cols.size > 0:
        icon_x_end = x_lo + int(black_cols[-1]) + 1
    else:
        icon_x_end = int(round(cw * 0.193))
    icon_x_end = int(np.clip(icon_x_end, int(cw * 0.182), int(cw * 0.205)))
    return bond_top, bond_bot, icon_x_end


def _extract_top_right_badge_mask(card_bgr: np.ndarray, max_y_frac: float = 0.225, min_x_frac: float = 0.785) -> np.ndarray:
    """精确抠取右上角斜切黑色前后排站位标多边形（仅用黑框连通域+填孔，彻底杜绝外部白发渗入与试用红标）。"""
    ch, cw = card_bgr.shape[:2]
    y1 = int(round(ch * max_y_frac))
    x0 = int(round(cw * min_x_frac))
    roi = card_bgr[:y1, x0:cw]
    rh, rw = roi.shape[:2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    chroma = roi.max(axis=2).astype(np.int16) - roi.min(axis=2).astype(np.int16)

    # 站位标外框是封闭深色斜切五边形，仅以深色无色差像素做连通域，绝不连通外部亮色发丝
    dark_u8 = ((gray < 52) & (chroma < 32)).astype(np.uint8)
    # 若有极细 1px 抗锯齿断口，轻微闭运算只闭合黑框自身
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    num, labels = cv2.connectedComponents(dark_u8, connectivity=4)
    target_lbl = 0
    for sy in range(2, min(14, rh)):
        for sx in range(rw - 2, max(0, rw - 14), -1):
            if labels[sy, sx] > 0:
                target_lbl = int(labels[sy, sx])
                break
        if target_lbl > 0:
            break

    badge_roi = (labels == target_lbl).astype(np.uint8) if target_lbl > 0 else np.zeros((rh, rw), dtype=np.uint8)
    # 填充外轮廓内部孔洞（完整包住内部两个白色/灰色方块，不碰外侧任何区域）
    contours, _ = cv2.findContours(badge_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(badge_roi)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 1, thickness=-1)
    else:
        filled = badge_roi

    # 外边缘做 1px 柔化过渡，内部保持 1.0
    mask_full = np.zeros((ch, cw), dtype=np.float32)
    eroded = cv2.erode(filled, np.ones((3, 3), np.uint8))
    soft = cv2.GaussianBlur(filled.astype(np.float32), (3, 3), 0.5)
    soft[eroded > 0] = 1.0
    soft[filled == 0] = 0.0
    mask_full[:y1, x0:cw] = soft
    return mask_full[:, :, None]


def synthesize_shop_card(
    base_card_bgr: np.ndarray,
    orig_bust_rgba: np.ndarray,
    target_bust_rgba: np.ndarray,
    role_label: str = "",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """精配准 + 差分文字蒙版合成商店皮肤卡。"""
    ch, cw = base_card_bgr.shape[:2]

    # Step 1: 用原皮 376×512 立绘与现有实拍商店卡做精确多尺度 NCC 配准
    ncc, scale, tx, ty = _align_bust_to_card(
        base_card_bgr,
        orig_bust_rgba,
        patch_box_frac=(0.05, 0.44, 0.05, 0.76),
        scale_range=(0.75, 1.35),
    )
    if ncc < 0.80:
        # 异常兜底：回退到跨角色实测标定的标准裁剪框
        bx0, by0, bx1, by1 = CANONICAL_SHOP_BOX
        scale = cw / (bx1 - bx0)
        tx = bx0 * scale
        ty = by0 * scale
        logger.warning("%s 商店卡配准 NCC=%.3f 偏低，回退标准裁剪框", role_label, ncc)

    bond_top, bond_bot, icon_x_end = _detect_bond_geometry(base_card_bgr)
    name_bar_top = min(ch - 1, bond_bot + 2)

    # 先用初采底色渲染原立绘以获得精确透明区，再采样精细纵向渐变底色
    init_bg = np.broadcast_to(_sample_initial_bg(base_card_bgr).reshape(1, 1, 3), (ch, cw, 3)).copy()
    _, orig_alpha = _render_bust_to_canvas(orig_bust_rgba, cw, ch, scale, tx, ty, init_bg)
    bg_layer = _build_bg_layer(base_card_bgr, orig_alpha, top_limit_y=bond_top)

    orig_aligned, _ = _render_bust_to_canvas(orig_bust_rgba, cw, ch, scale, tx, ty, bg_layer)
    skin_aligned, _ = _render_bust_to_canvas(target_bust_rgba, cw, ch, scale, tx, ty, bg_layer)

    out = skin_aligned.copy()

    # Step 2: 标定羁绊栏暗色半透明蒙版 keep_ratio (= 1 - alpha_dark)
    base_f = base_card_bgr.astype(np.float32)
    roi_r = base_f[bond_top + 4 : bond_bot - 4, int(cw * 0.62) : int(cw * 0.96)]
    roi_o = orig_aligned[bond_top + 4 : bond_bot - 4, int(cw * 0.62) : int(cw * 0.96)]
    valid_dark = (roi_o.mean(axis=2) > 42.0) & (roi_r.mean(axis=2) < 120.0)
    if int(valid_dark.sum()) > 80:
        keep_ratio = float(np.median(roi_r[valid_dark] / np.maximum(roi_o[valid_dark], 1.0)))
        keep_ratio = float(np.clip(keep_ratio, 0.17, 0.29))
    else:
        keep_ratio = 0.23

    # Step 3: 精确提取羁绊栏文字/图标/分隔线透明蒙版，并无痕合成到新皮肤底图上
    # 3a) 右侧半透明文字区 [bond_top : bond_bot+1, icon_x_end : cw-3]
    b_y0, b_y1 = bond_top, bond_bot + 1
    t_x0, t_x1 = icon_x_end, cw - 3

    base_text_roi = base_f[b_y0:b_y1, t_x0:t_x1]
    orig_text_roi = orig_aligned[b_y0:b_y1, t_x0:t_x1]
    skin_text_roi = skin_aligned[b_y0:b_y1, t_x0:t_x1]

    dark_orig = keep_ratio * orig_text_roi
    dark_skin = keep_ratio * skin_text_roi

    diff = np.maximum(0.0, base_text_roi - dark_orig)
    min_diff = diff.min(axis=2)
    base_gray = base_text_roi.mean(axis=2)
    chroma = base_text_roi.max(axis=2) - base_text_roi.min(axis=2)

    # 滞后阈值文字种子：dark_orig 最大不超过 0.29*255≈74，因此 min_diff > 72 且低色差必为真实白字笔画
    text_seed = ((min_diff > 72.0) & (base_gray > 105.0) & (chroma < 52.0)).astype(np.uint8)
    # 2px 膨胀囊括全部抗锯齿汉字边缘像素
    text_zone = cv2.dilate(text_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)

    denom = np.maximum(255.0 - dark_orig.mean(axis=2), 80.0)
    alpha_raw = np.clip(min_diff / denom, 0.0, 1.0)
    alpha_text = np.where((text_zone > 0) & (chroma < 68.0) & (alpha_raw > 0.04), alpha_raw, 0.0)

    # 检测羁绊行之间的 1~2px 均匀浅灰水平分隔线（整行中位残差明显偏高）
    row_med_diff = np.median(min_diff[:, int((t_x1 - t_x0) * 0.25) : int((t_x1 - t_x0) * 0.92)], axis=1)
    div_rows = np.where(row_med_diff > 14.0)[0]
    for ry in div_rows:
        # 均匀平滑 1px 浅灰分隔线，无噪点断续
        line_alpha = float(np.clip(row_med_diff[ry] / 170.0, 0.14, 0.28))
        alpha_text[ry, :] = np.maximum(alpha_text[ry, :], line_alpha)

    a3 = alpha_text[:, :, None]
    out[b_y0:b_y1, t_x0:t_x1] = a3 * 255.0 + (1.0 - a3) * dark_skin

    # 3b) 左侧黑底白羁绊图标区 [b_y0 : b_y1, 3 : icon_x_end]
    # 该区域底色几乎纯黑（keep ≈ 0.05），图标为纯白，同时保留行间细灰线
    icon_base = base_f[b_y0:b_y1, 3:icon_x_end]
    icon_skin = skin_aligned[b_y0:b_y1, 3:icon_x_end]
    icon_gray = icon_base.mean(axis=2)
    icon_chroma = icon_base.max(axis=2) - icon_base.min(axis=2)
    alpha_icon = np.clip((icon_gray - 16.0) / (248.0 - 16.0), 0.0, 1.0)
    alpha_icon = np.where(icon_chroma < 45.0, alpha_icon, 0.0)
    ai3 = alpha_icon[:, :, None]
    out[b_y0:b_y1, 3:icon_x_end] = ai3 * 255.0 + (1.0 - ai3) * (0.04 * icon_skin)

    # 3c) 羁绊栏与底部姓名栏之间 2px 纯黑底边 + 完整不透明底部姓名/费用栏
    out[name_bar_top:, :] = base_f[name_bar_top:, :]

    # Step 4: 右上角斜切站位标（仅复制连通多边形，绝不带入「试用」红标）
    badge_mask = _extract_top_right_badge_mask(base_card_bgr, max_y_frac=0.225, min_x_frac=0.785)
    out = badge_mask * base_f + (1.0 - badge_mask) * out

    # Step 5: 外侧 3px 卡牌黑边
    out[:3, :] = base_f[:3, :]
    out[:, :3] = base_f[:, :3]
    out[:, -3:] = base_f[:, -3:]

    meta = {
        "ncc": round(ncc, 4),
        "scale": round(scale, 4),
        "bust_box": [round(tx / scale, 1), round(ty / scale, 1), round((tx + cw) / scale, 1), round((ty + ch) / scale, 1)],
        "bond_y": [bond_top, bond_bot],
        "icon_x_end": icon_x_end,
        "keep_ratio": round(keep_ratio, 3),
    }
    return np.clip(out, 0, 255).astype(np.uint8), meta


def synthesize_low_card(
    base_low_bgr: Optional[np.ndarray],
    base_shop_bgr: np.ndarray,
    orig_bust_rgba: np.ndarray,
    target_bust_rgba: np.ndarray,
    role_label: str = "",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """按标定缩放比例直接从 376×512 皮肤立绘精裁合成棋盘/备战席低阶头像。"""
    use_real_low = False
    ncc = 0.0
    scale = 1.0
    tx = 0.0
    ty = 0.0

    # 如果存在实拍直立低阶头像，先尝试精确配准（斜透视如风堇 NCC<0.85 则自动采用标准直立框）
    if base_low_bgr is not None:
        ncc, scale, tx, ty = _align_bust_to_card(
            base_low_bgr,
            orig_bust_rgba,
            patch_box_frac=(0.10, 0.68, 0.08, 0.70),
            scale_range=(0.45, 1.15),
        )
        if ncc >= 0.85:
            use_real_low = True

    if use_real_low and base_low_bgr is not None:
        lh, lw = base_low_bgr.shape[:2]
        init_bg = np.broadcast_to(_sample_initial_bg(base_low_bgr).reshape(1, 1, 3), (lh, lw, 3)).copy()
        _, orig_alpha = _render_bust_to_canvas(orig_bust_rgba, lw, lh, scale, tx, ty, init_bg)
        bg_layer = _build_bg_layer(base_low_bgr, orig_alpha, top_limit_y=int(lh * 0.88))
    else:
        lw, lh = CANONICAL_LOW_SIZE
        bx0, by0, bx1, by1 = CANONICAL_LOW_BOX
        scale = lw / (bx1 - bx0)
        tx = bx0 * scale
        ty = by0 * scale
        # 用商店卡采样稀有度底色
        shop_bg = _sample_initial_bg(base_shop_bgr)
        bg_layer = np.broadcast_to(shop_bg.reshape(1, 1, 3), (lh, lw, 3)).copy()

    skin_comp, _ = _render_bust_to_canvas(target_bust_rgba, lw, lh, scale, tx, ty, bg_layer)
    out = skin_comp.copy()

    if use_real_low and base_low_bgr is not None:
        base_f = base_low_bgr.astype(np.float32)
        # 右上角斜切站位标（精确连通多边形）
        badge_mask = _extract_top_right_badge_mask(base_low_bgr, max_y_frac=0.32, min_x_frac=0.68)
        out = badge_mask * base_f + (1.0 - badge_mask) * out
        # 精准定位底部稀有度实心色条上方的纯黑分隔线（避免带入星级 ★★ / ☾1 发光溢出）
        y_scan0, y_scan1 = int(round(lh * 0.88)), int(round(lh * 0.96))
        row_med = np.median(base_low_bgr[y_scan0:y_scan1, int(lw * 0.15) : int(lw * 0.85)].mean(axis=2), axis=1)
        sep_candidates = np.where(row_med < 32.0)[0]
        bar_y = y_scan0 + int(sep_candidates[-1]) if sep_candidates.size > 0 else int(round(lh * 0.925))
        out[bar_y:, :] = base_f[bar_y:, :]
        out[:2, :] = base_f[:2, :]
        out[:, :2] = base_f[:, :2]
        out[:, -2:] = base_f[:, -2:]
    else:
        # 从商店卡提取精确右上角站位标与底部费用稀有度色条颜色
        sh, sw = base_shop_bgr.shape[:2]
        shop_badge_mask = _extract_top_right_badge_mask(base_shop_bgr, max_y_frac=0.225, min_x_frac=0.785)
        ys_b, xs_b = np.where(shop_badge_mask[:, :, 0] > 0.5)
        if ys_b.size > 20:
            by_max = int(ys_b.max()) + 1
            bx_min = int(xs_b.min())
            crop_b = base_shop_bgr[:by_max, bx_min:sw]
            crop_m = shop_badge_mask[:by_max, bx_min:sw]
            target_bw = int(round(lw * 0.285))
            target_bh = int(round(target_bw * (crop_b.shape[0] / max(1, crop_b.shape[1]))))
            rb = cv2.resize(crop_b, (target_bw, target_bh), interpolation=cv2.INTER_AREA).astype(np.float32)
            rm = cv2.resize(crop_m, (target_bw, target_bh), interpolation=cv2.INTER_AREA)[:, :, None]
            out[:target_bh, lw - target_bw :] = rm * rb + (1.0 - rm) * out[:target_bh, lw - target_bw :]

        # 从商店卡底部姓名栏右侧纯净区域采样稀有度色条色值
        rarity_patch = base_shop_bgr[int(sh * 0.87) : int(sh * 0.96), int(sw * 0.35) : int(sw * 0.58)]
        rarity_col = np.median(rarity_patch.reshape(-1, 3), axis=0).astype(np.float32)
        bar_y = int(round(lh * 0.905))
        out[bar_y : bar_y + 2, :] = 18.0
        out[bar_y + 2 : lh - 2, 2 : lw - 2] = rarity_col
        out[:2, :] = 18.0
        out[-2:, :] = 18.0
        out[:, :2] = 18.0
        out[:, -2:] = 18.0

    meta = {
        "mode": "aligned_real_low" if use_real_low else "canonical_box",
        "ncc": round(ncc, 4),
        "size": [lw, lh],
        "bust_box": [round(tx / scale, 1), round(ty / scale, 1), round((tx + lw) / scale, 1), round((ty + lh) / scale, 1)],
    }
    return np.clip(out, 0, 255).astype(np.uint8), meta


def sync_xuzhao_alias() -> None:
    """将「虚照」与「xz」同步注册为「星神★阿哈」的标准别名。"""
    for p in (DATA_DIR / "character_alias.json", GALLERY_DIR / "character_alias.json"):
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        d["虚照"] = "星神★阿哈"
        d["xz"] = "星神★阿哈"
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("已同步别名: 虚照 / xz -> 星神★阿哈")


def build_all() -> Dict[str, Any]:
    sync_xuzhao_alias()
    generated_shop: Dict[str, Any] = {}
    generated_low: Dict[str, Any] = {}
    failed: List[str] = []

    align_cache = SKIN_CACHE_DIR / "orig_align"
    align_cache.mkdir(parents=True, exist_ok=True)

    for spec in SKIN_SPECS:
        role = spec["role"]
        key = spec["key"]
        base_shop_path = CHARS_DIR / f"{key}.png"
        base_low_path = CHARS_LOW_DIR / f"{key}.png"
        base_shop = _imread_bgr(base_shop_path)
        # 若 synth_base_low 指定为 <key>.png（如 sparxie / xd），则不要把上一次生成的合成图当作实拍参考
        is_base_low_synthetic = spec.get("synth_base_low") == f"{key}.png"
        base_low = None if is_base_low_synthetic else _imread_bgr(base_low_path)

        if base_shop is None:
            failed.append(f"{role}({key}): missing {base_shop_path}")
            continue

        orig_bust = _download_rgba(spec["base_bust_url"], align_cache / f"{key}_orig_376x512.png")
        target_bust = _download_rgba(spec["target_bust_url"], SKIN_CACHE_DIR / f"{key}_bust.png")
        if orig_bust is None or target_bust is None:
            failed.append(f"{role}({key}): bust download failed")
            continue

        # 1) 商店大图（精配准 + 半透明羁绊文字差分蒙版）
        if spec.get("target_shop"):
            shop_img, shop_meta = synthesize_shop_card(base_shop, orig_bust, target_bust, role_label=role)
            dst_shop = CHARS_DIR / spec["target_shop"]
            if _imwrite_png(dst_shop, shop_img):
                generated_shop[spec["target_shop"]] = shop_meta
                logger.info("生成商店皮肤/补齐卡: %s (%s) %s", dst_shop.name, role, shop_meta)

        # 2) 棋盘/备战席低阶头像（目标皮肤/补齐版本，按标定比例从 376×512 精裁）
        if spec.get("target_low"):
            low_img, low_meta = synthesize_low_card(base_low, base_shop, orig_bust, target_bust, role_label=role)
            dst_low = CHARS_LOW_DIR / spec["target_low"]
            if _imwrite_png(dst_low, low_img):
                generated_low[spec["target_low"]] = low_meta
                logger.info("生成低阶皮肤/补齐头像: %s (%s) %s", dst_low.name, role, low_meta)

        # 3) 补齐原本缺失的基准低阶头像（火花原皮 sparxie.png / 遐蝶皮肤 xd.png）
        if spec.get("synth_base_low"):
            base_low_img, base_low_meta = synthesize_low_card(
                None, base_shop, orig_bust, orig_bust, role_label=f"{role}-base"
            )
            dst_base_low = CHARS_LOW_DIR / spec["synth_base_low"]
            if _imwrite_png(dst_base_low, base_low_img):
                generated_low[spec["synth_base_low"]] = base_low_meta
                logger.info("补齐基准低阶头像: %s (%s) %s", dst_base_low.name, role, base_low_meta)

    # 缓存非 S2 池皮肤（阮·梅·雪绽梅笺）至备用目录
    reserved: List[str] = []
    for rspec in RESERVE_SKINS:
        rdir = SKIN_RESERVE_DIR / rspec["folder"]
        b_ok = _download_rgba(rspec["bust_url"], rdir / "bust.png") is not None
        a_ok = _download_rgba(rspec["avatar_url"], rdir / "avatar.png") is not None
        if b_ok or a_ok:
            reserved.append(f"{rspec['role']}({rspec['skin_name']})")

    # 强制刷新 DINOv2 图库特征缓存
    from deep_metric.metric_engine import DeepMetricEngine

    engine = DeepMetricEngine()
    engine.refresh_gallery(force=True)

    summary = {
        "generated_shop_templates": generated_shop,
        "generated_low_templates": generated_low,
        "reserved_non_s2_skins": reserved,
        "failed": failed,
        "gallery_total_templates": len(engine.gallery.labels),
    }
    logger.info("方案 A (精配准+差分蒙版) 汇总: %s", json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    res = build_all()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if res["failed"]:
        raise SystemExit(1)
