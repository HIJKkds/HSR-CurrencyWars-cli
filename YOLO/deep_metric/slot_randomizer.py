# -*- coding: utf-8 -*-
"""
deep_metric/slot_randomizer.py
==============================
Asset-Driven Domain Randomization (ADD-R): 面向星铁货币战争 S2 棋盘槽位的高仿真样本合成器。

针对真实棋盘采集链路中会出现的所有域偏移做显式建模:
  1. 真实 1~4 星透明星标叠加 (autochess/assets/templates/stars/star_{1,2,3,4}.png);
  2. 左上角绿色推荐大拇指角标 / 右上角白色装备角标;
  3. 半透明青蓝/金光提示横幅、辉光、斜向高光条 (备战阶段横幅/护盾/羁绊特效);
  4. 棋盘 3D 透视梯形畸变 (keystone ±12°)、轻微旋转;
  5. YOLO 框裁切抖动 (±10% 平移 / ±12% 缩放) 与真实棋盘背景合成;
  6. 分辨率退化 (720p/1080p/2K/4K 缩放模糊)、JPEG 压缩、色温/亮度/饱和度扰动、噪声;
  7. Cutout / 同类内 Mixup (保持标签干净)。

所有素材均来自 gallery 与官方立绘, 训练时按视角加权采样, 不存在"验证集泄漏进训练集"
(留出视角 seen=heldout 只在验证中使用)。
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))

from utils.image_io import imread_unicode as _shared_imread_unicode

import cv2
import numpy as np

from arcface_taxonomy import (
    ASSETS_DIR,
    EMPTY_CATEGORY,
    GALLERY_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    Taxonomy,
    collect_empty_views,
    resolve_view_path,
)
try:
    from deep_metric.paths import APP_DIR
except ImportError:
    from paths import APP_DIR

STAR_DIR = APP_DIR / "assets" / "templates" / "stars"
BOARD_BG_DIR = ASSETS_DIR / "board_bg"

# ImageNet 归一化 (与 metric_engine.py 完全一致, 保证与旧链路可对比)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 游戏内常见底色 (深靛蓝/紫罗兰棋盘 + 稀有度边框)
_BOARD_PALETTE = [
    ((28, 24, 58), (52, 44, 92)),
    ((22, 20, 46), (44, 38, 78)),
    ((36, 30, 66), (64, 52, 110)),
    ((18, 26, 52), (36, 52, 96)),
    ((44, 26, 64), (78, 46, 104)),
]
_RARITY_BORDER = [
    (255, 226, 140),  # 金 5★
    (216, 168, 255),  # 紫 4★
    (150, 200, 255),  # 蓝 3★
    (150, 236, 190),  # 绿 2★
]
_BANNER_COLORS = [(255, 236, 150), (255, 210, 120), (150, 244, 255), (120, 220, 255)]


def imread_unicode(path: Union[str, Path], flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    """Windows 中文路径安全的图像读取（委托至 YOLO/utils/image_io.py）。"""
    return _shared_imread_unicode(path, flags=flags)


def to_rgba(img: np.ndarray) -> np.ndarray:
    """统一转 RGBA (本模块内部一律使用 RGB 通道序, 与 cv2 默认 BGR 相反)。"""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)
    return img


def imread_rgba(path: Path) -> Optional[np.ndarray]:
    """读取图像并统一为 RGB 通道序的 RGBA。"""
    img = imread_unicode(path)
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return None


def _linear_gradient(h: int, w: int, c0: Sequence[int], c1: Sequence[int], angle: float = 90.0) -> np.ndarray:
    """生成线性渐变底图 (RGB)。"""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(h, 1, 1)
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, w, 1)
    rad = math.radians(angle)
    t = np.clip(yy * math.sin(rad) + xx * math.cos(rad), 0.0, 1.0)
    c0 = np.array(c0, dtype=np.float32).reshape(1, 1, 3)
    c1 = np.array(c1, dtype=np.float32).reshape(1, 1, 3)
    return (c0 * (1.0 - t) + c1 * t).astype(np.float32)


def _rounded_mask(h: int, w: int, radius: int) -> np.ndarray:
    """圆角矩形掩码 (uint8 0/255)。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    r = int(max(1, min(radius, min(h, w) // 2)))
    cv2.rectangle(mask, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def _fit_cover(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """等比缩放铺满目标尺寸后中心裁剪 (保持画面不变形)。"""
    ih, iw = img.shape[:2]
    if ih <= 0 or iw <= 0:
        return np.zeros((h, w, img.shape[2] if img.ndim == 3 else 3), dtype=np.uint8)
    scale = max(w / float(iw), h / float(ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    x0 = max(0, (nw - w) // 2)
    y0 = max(0, (nh - h) // 2)
    return resized[y0 : y0 + h, x0 : x0 + w]


def _fit_contain(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """等比缩放完整放入目标尺寸 (补透明边)。"""
    ih, iw = img.shape[:2]
    scale = min(w / float(iw), h / float(ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((h, w, resized.shape[2]), dtype=np.uint8)
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _alpha_composite(dst_rgb: np.ndarray, src_rgba: np.ndarray, x: int, y: int, alpha_mul: float = 1.0) -> None:
    """把 RGBA 贴到 RGB 画布上 (原地, 自动裁剪)。"""
    sh, sw = src_rgba.shape[:2]
    dh, dw = dst_rgb.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dw, x + sw), min(dh, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - x, y0 - y
    patch = src_rgba[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)].astype(np.float32)
    a = (patch[..., 3:4] / 255.0) * float(alpha_mul)
    dst = dst_rgb[y0:y1, x0:x1].astype(np.float32)
    blended = dst[..., :3] * (1.0 - a) + patch[..., :3] * a
    dst_rgb[y0:y1, x0:x1, :3] = blended.astype(np.uint8)
    if dst_rgb.shape[2] == 4:
        dst_rgb[y0:y1, x0:x1, 3] = 255


def _rotate_rgba(img: np.ndarray, angle: float) -> np.ndarray:
    """绕中心旋转并自动扩边 (RGBA)。"""
    if abs(angle) < 0.05:
        return img
    h, w = img.shape[:2]
    diag = int(math.ceil(math.hypot(h, w))) + 2
    canvas = np.zeros((diag, diag, 4), dtype=np.uint8)
    ox, oy = (diag - w) // 2, (diag - h) // 2
    canvas[oy : oy + h, ox : ox + w] = img
    m = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle, 1.0)
    return cv2.warpAffine(canvas, m, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))


def _draw_thumb_badge(rng: np.random.Generator, d: int) -> np.ndarray:
    """绘制左上角绿色推荐大拇指角标 (RGBA, 4x 超采样抗锯齿)。"""
    S = max(12, int(d)) * 4
    img = np.zeros((S, S, 4), dtype=np.uint8)
    cx = cy = S // 2
    r = int(S * 0.48)
    cv2.circle(img, (cx, cy), r, (56, 208, 160, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(r * 0.90), (86, 232, 186, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(r * 0.86), (110, 246, 208, 255), -1, lineType=cv2.LINE_AA)
    # 大拇指 (拳头 + 竖起的拇指) 多边形
    poly = np.array(
        [
            (0.38, 0.48), (0.42, 0.31), (0.47, 0.26), (0.55, 0.27),
            (0.60, 0.33), (0.60, 0.47), (0.72, 0.47), (0.75, 0.53),
            (0.74, 0.74), (0.70, 0.80), (0.40, 0.80), (0.38, 0.74),
        ],
        dtype=np.float32,
    )
    poly = (poly * S).astype(np.int32)
    cv2.fillPoly(img, [poly], (255, 255, 255, 255), lineType=cv2.LINE_AA)
    # 右上小星光, 与游戏内角标高光一致
    cv2.circle(img, (int(S * 0.74), int(S * 0.24)), max(1, int(S * 0.045)), (255, 255, 255, 235), -1, cv2.LINE_AA)
    cv2.circle(img, (int(S * 0.80), int(S * 0.30)), max(1, int(S * 0.025)), (255, 255, 255, 200), -1, cv2.LINE_AA)
    out = cv2.resize(img, (int(d), int(d)), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        out = _rotate_rgba(out, float(rng.uniform(-12, 12)))
    return out


class SlotRandomizer:
    """把 gallery/官方立绘资产合成为"真机棋盘槽位"风格样本。"""

    #: 各视角采样权重 (训练)
    VIEW_WEIGHTS = {
        "char_low": 0.40,
        "char_high": 0.22,
        "portrait": 0.24,
        "skin": 0.14,
        "item": 0.62,
        "equip_icon": 0.38,
        "empty": 1.0,
        "partner": 1.0,
        "special": 1.0,
    }

    def __init__(
        self,
        taxonomy: Taxonomy,
        size: int = 192,
        cache_size: int = 160,
        allow_heldout: bool = False,
    ):
        self.tax = taxonomy
        self.size = int(size)
        self.allow_heldout = bool(allow_heldout)
        self._cache: Dict[str, np.ndarray] = {}
        self._cache_order: List[str] = []
        self._cache_size = int(cache_size)
        self._star_tpl: Dict[int, np.ndarray] = {}
        for n in (1, 2, 3, 4):
            p = STAR_DIR / f"star_{n}.png"
            img = imread_rgba(p)
            if img is not None:
                self._star_tpl[n] = img
        self._bg_paths: List[Path] = []
        if BOARD_BG_DIR.is_dir():
            self._bg_paths = sorted(BOARD_BG_DIR.glob("*.png"))
        self._bg_canvases: List[np.ndarray] = self._build_bg_pool(int(cache_size), size=int(size))
        tax_empty = list(getattr(taxonomy, "empty_views", None) or [])
        cls_empty = [v for c in taxonomy.classes if c.category == EMPTY_CATEGORY for v in c.views]
        self._empty_views = cls_empty or tax_empty or collect_empty_views(GALLERY_DIR)

    # ---------------- 资产加载 ----------------
    def _load(self, rel_path: str) -> Optional[np.ndarray]:
        cached = self._cache.get(rel_path)
        if cached is not None:
            return cached
        img = imread_rgba(resolve_view_path(rel_path))
        if img is None:
            return None
        if len(self._cache_order) >= self._cache_size:
            old = self._cache_order.pop(0)
            self._cache.pop(old, None)
        self._cache[rel_path] = img
        self._cache_order.append(rel_path)
        return img

    def _pick_view(self, cls, rng: np.random.Generator, allow_heldout: bool):
        views = cls.views if allow_heldout else [v for v in cls.views if not v.heldout]
        if not views:
            views = cls.views
        if not views:
            return None
        weights = np.array([self.VIEW_WEIGHTS.get(v.kind, 0.3) for v in views], dtype=np.float64)
        weights = weights / weights.sum()
        return views[int(rng.choice(len(views), p=weights))]

    # ---------------- 卡片合成 ----------------
    def _compose_card(self, view, cls, rng: np.random.Generator, strength: float) -> np.ndarray:
        """返回 RGBA 卡片 (含星标/角标), 尚未做透视。"""
        art = self._load(view.path)
        if art is None:
            art = np.zeros((64, 64, 4), dtype=np.uint8)
            art[..., :3] = 60
            art[..., 3] = 255
        base_h = int(round(rng.uniform(214, 258)))
        kind = view.kind
        if kind in ("char_low", "char_high"):
            aspect = art.shape[1] / float(max(1, art.shape[0]))
            aspect = float(np.clip(aspect * rng.uniform(0.96, 1.04), 0.62, 1.02))
            card_w = int(round(base_h * aspect))
            card = _fit_cover(art, card_w, base_h)
            card[..., 3] = 255
            card = self._apply_corner_badges(card, rng, strength)
            card = self._apply_stars(card, rng, strength)
            return card
        if kind == "special" and float(art[..., 3].mean()) > 240.0:
            aspect = art.shape[1] / float(max(1, art.shape[0]))
            aspect = float(np.clip(aspect * rng.uniform(0.96, 1.04), 0.62, 1.05))
            card_w = int(round(base_h * aspect))
            card = _fit_cover(art, card_w, base_h)
            card[..., 3] = 255
            return card
        if kind in ("portrait", "skin"):
            aspect = float(rng.uniform(0.72, 0.86))
            card_w = int(round(base_h * aspect))
            c0, c1 = _BOARD_PALETTE[int(rng.integers(0, len(_BOARD_PALETTE)))]
            bg = _linear_gradient(base_h, card_w, c0, c1, float(rng.uniform(60, 120))).astype(np.uint8)
            card = np.dstack([bg, np.full((base_h, card_w), 255, dtype=np.uint8)])
            inset = max(2, int(round(min(base_h, card_w) * rng.uniform(0.02, 0.05))))
            inner_w = max(8, card_w - 2 * inset)
            inner_h = max(8, base_h - 2 * inset)
            art_fit = _fit_cover(art, inner_w, inner_h)
            _alpha_composite(card, art_fit, inset, inset)
            border = _RARITY_BORDER[int(rng.integers(0, len(_RARITY_BORDER)))]
            mask = _rounded_mask(inner_h, inner_w, int(min(inner_w, inner_h) * 0.10))
            edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            roi = card[inset : inset + inner_h, inset : inset + inner_w]
            sel = edge > 0
            if sel.any():
                px = roi[sel].astype(np.float32)
                px[:, :3] = px[:, :3] * 0.25 + np.array(border, dtype=np.float32) * 0.75
                roi[sel] = px.astype(np.uint8)
            card = self._apply_corner_badges(card, rng, strength)
            card = self._apply_stars(card, rng, strength)
            return card
        # items / partners 统一按图标卡处理
        side = int(round(base_h * rng.uniform(0.62, 0.78)))
        c0, c1 = _BOARD_PALETTE[int(rng.integers(0, len(_BOARD_PALETTE)))]
        bg = _linear_gradient(side, side, c0, c1, float(rng.uniform(30, 150))).astype(np.uint8)
        card = np.dstack([bg, np.full((side, side), 255, dtype=np.uint8)])
        inset = max(2, int(round(side * rng.uniform(0.05, 0.10))))
        inner = side - 2 * inset
        art_fit = _fit_contain(art, inner, inner)
        _alpha_composite(card, art_fit, inset, inset)
        border = _RARITY_BORDER[int(rng.integers(0, len(_RARITY_BORDER)))]
        thickness = max(2, int(round(side * 0.035)))
        cv2.rectangle(
            card,
            (thickness // 2, thickness // 2),
            (side - 1 - thickness // 2, side - 1 - thickness // 2),
            tuple(int(v) for v in border) + (255,),
            thickness,
            lineType=cv2.LINE_AA,
        )
        if rng.random() < 0.35 * strength:
            card = _rounded_corners(card, int(side * 0.12))
        return card

    def _apply_corner_badges(self, card: np.ndarray, rng: np.random.Generator, strength: float, force: bool = False) -> np.ndarray:
        """右上角白色装备角标 + 左上角绿色推荐角标。"""
        h, w = card.shape[:2]
        if force or rng.random() < 0.55 * min(2.0, strength):
            sq = int(round(min(h, w) * rng.uniform(0.16, 0.26)))
            badge = np.zeros((sq, sq, 4), dtype=np.uint8)
            badge[..., :3] = 255 if rng.random() < 0.5 else 232
            badge[..., 3] = 255
            inner = int(sq * 0.55)
            off = (sq - inner) // 2
            badge[off : off + inner, off : off + inner, :3] = 20
            x = w - sq - int(round(w * rng.uniform(0.01, 0.05)))
            y = int(round(h * rng.uniform(0.02, 0.12)))
            _alpha_composite(card, badge, x, y, float(rng.uniform(0.85, 1.0)))
        if force or rng.random() < 0.42 * min(2.0, strength):
            d = int(round(min(h, w) * rng.uniform(0.18, 0.30)))
            badge = _draw_thumb_badge(rng, d)
            x = int(round(w * rng.uniform(0.02, 0.10)))
            y = int(round(h * rng.uniform(0.02, 0.12)))
            _alpha_composite(card, badge, x, y, float(rng.uniform(0.85, 1.0)))
        return card

    def _apply_stars(self, card: np.ndarray, rng: np.random.Generator, strength: float, force_n: Optional[int] = None) -> np.ndarray:
        """底部居中叠加真实 1~4 星透明星标 (先抹掉原星标带, 再贴模板)。"""
        if not self._star_tpl:
            return card
        h, w = card.shape[:2]
        n = int(force_n) if force_n else int(rng.choice([1, 2, 3, 4], p=[0.25, 0.30, 0.25, 0.20]))
        n = int(np.clip(n, 1, 4))
        band_h = max(8, int(round(h * rng.uniform(0.10, 0.17))))
        y0 = h - band_h - int(round(h * rng.uniform(0.0, 0.03)))
        y0 = int(np.clip(y0, max(4, h // 2), h - band_h))
        if rng.random() < 0.70 * min(1.6, strength):
            src = card[max(0, y0 - 2 * band_h) : y0]
            if src.shape[0] >= 3:
                fill = cv2.resize(src, (w, band_h), interpolation=cv2.INTER_LINEAR)
                card[y0 : y0 + band_h, :, :3] = fill[..., :3]
        tpl = self._star_tpl[n]
        target_h = max(7, int(round(band_h * rng.uniform(0.72, 1.12))))
        k = target_h / float(tpl.shape[0])
        tpl_r = cv2.resize(tpl, (max(2, int(round(tpl.shape[1] * k))), target_h), interpolation=cv2.INTER_AREA)
        tw = tpl_r.shape[1]
        if tw > int(w * 0.92):
            k2 = (w * 0.92) / float(tw)
            tpl_r = cv2.resize(tpl_r, (max(2, int(round(tw * k2))), max(2, int(round(target_h * k2)))), interpolation=cv2.INTER_AREA)
            tw = tpl_r.shape[1]
        x = int(round((w - tw) / 2.0 + rng.uniform(-0.03, 0.03) * w))
        y = int(np.clip(y0 + (band_h - tpl_r.shape[0]) // 2, 0, h - tpl_r.shape[0]))
        _alpha_composite(card, tpl_r, x, y, float(rng.uniform(0.80, 1.0)))
        return card


    # ---------------- 透视 / 背景 / 裁切 / 屏幕特效 / 退化 ----------------
    def _warp_card(self, card: np.ndarray, rng: np.random.Generator, strength: float, force: bool = False) -> np.ndarray:
        h, w = card.shape[:2]
        do_warp = force or (rng.random() < min(0.95, 0.55 * strength))
        if do_warp:
            theta = float(rng.uniform(-12.0, 12.0)) * min(1.0, strength)
            k = h * math.tan(math.radians(theta)) * 0.5
            jx = w * 0.025
            jy = h * 0.02
            dst = np.array(
                [
                    [0.0 + k + rng.uniform(-jx, jx), 0.0 + rng.uniform(-jy, jy)],
                    [w - 1.0 - k + rng.uniform(-jx, jx), 0.0 + rng.uniform(-jy, jy)],
                    [w - 1.0 - k + rng.uniform(-jx, jx), h - 1.0 + rng.uniform(-jy, jy)],
                    [0.0 + k + rng.uniform(-jx, jx), h - 1.0 + rng.uniform(-jy, jy)],
                ],
                dtype=np.float32,
            )
            src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            m = cv2.getPerspectiveTransform(src, dst)
            corners = cv2.perspectiveTransform(src.reshape(1, -1, 2), m).reshape(-1, 2)
            minx, miny = float(np.floor(corners[:, 0].min())), float(np.floor(corners[:, 1].min()))
            maxx, maxy = float(np.ceil(corners[:, 0].max())), float(np.ceil(corners[:, 1].max()))
            pad = 4
            m[0, 2] -= minx - pad
            m[1, 2] -= miny - pad
            out_w = int(maxx - minx + 2 * pad)
            out_h = int(maxy - miny + 2 * pad)
            card = cv2.warpPerspective(
                card, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
            )
        if rng.random() < min(0.8, 0.35 * strength):
            card = _rotate_rgba(card, float(rng.uniform(-4.0, 4.0)) * strength)
        return card

    def _build_bg_pool(self, n: int, size: int) -> List[np.ndarray]:
        """预渲染真实棋盘背景画布缓存 (避免每次双线性放大 320px 补丁)。"""
        canvases: List[np.ndarray] = []
        side = max(384, size * 2)
        if self._bg_paths:
            rng = np.random.default_rng(20261128)
            picks = rng.choice(len(self._bg_paths), size=min(len(self._bg_paths), max(8, n // 8)), replace=False)
            for i in picks:
                img = imread_rgba(self._bg_paths[int(i)])
                if img is None:
                    continue
                up = cv2.resize(img[..., :3], (side, side), interpolation=cv2.INTER_LINEAR)
                canvases.append(up)
        for i in range(6):
            c0, c1 = _BOARD_PALETTE[i % len(_BOARD_PALETTE)]
            grad = _linear_gradient(side, side, c0, c1, 20.0 + 30.0 * i).astype(np.uint8)
            canvases.append(grad)
        return canvases

    def _background(self, rng: np.random.Generator, size: Tuple[int, int]) -> np.ndarray:
        H, W = size
        if self._bg_canvases:
            bg = self._bg_canvases[int(rng.integers(0, len(self._bg_canvases)))]
            bh, bw = bg.shape[:2]
            if bh >= H and bw >= W:
                ox = int(rng.integers(0, bw - W + 1))
                oy = int(rng.integers(0, bh - H + 1))
                out = bg[oy : oy + H, ox : ox + W].copy()
            else:
                out = cv2.resize(bg, (max(W, bw), max(H, bh)), interpolation=cv2.INTER_LINEAR)
                ox = int(rng.integers(0, max(1, out.shape[1] - W)))
                oy = int(rng.integers(0, max(1, out.shape[0] - H)))
                out = out[oy : oy + H, ox : ox + W].copy()
            if rng.random() < 0.5:
                out = np.clip(out.astype(np.float32) * float(rng.uniform(0.85, 1.12)) + rng.uniform(-8, 8), 0, 255).astype(np.uint8)
            return out
        bg = np.full((H, W, 3), 34, dtype=np.uint8)
        return bg

    def _paste_on_bg(self, card: np.ndarray, rng: np.random.Generator, strength: float) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        ch, cw = card.shape[:2]
        canvas = int(round(max(ch, cw) * rng.uniform(1.30, 1.60)))
        bg = self._background(rng, (canvas, canvas))
        max_x = max(0, canvas - cw)
        max_y = max(0, canvas - ch)
        x = int(round(max_x * float(rng.uniform(0.25, 0.75))))
        y = int(round(max_y * float(rng.uniform(0.22, 0.78))))
        # 卡片投影 (只在实际覆盖的 ROI 上计算, 避免整画布浮点运算)
        sx, sy = x + int(rng.integers(2, 6)), y + int(rng.integers(3, 8))
        pad = 8
        rx0, ry0 = max(0, sx - pad), max(0, sy - pad)
        rx1, ry1 = min(canvas, sx + cw + pad), min(canvas, sy + ch + pad)
        if rx1 > rx0 and ry1 > ry0:
            alpha = card[..., 3].astype(np.float32) / 255.0
            sh = cv2.GaussianBlur(alpha * 255.0, (0, 0), sigmaX=3.0, sigmaY=3.0) * 0.55
            layer = np.ones((ry1 - ry0, rx1 - rx0), dtype=np.float32)
            ox0, oy0 = max(rx0, sx), max(ry0, sy)
            ox1, oy1 = min(rx1, sx + cw), min(ry1, sy + ch)
            if ox1 > ox0 and oy1 > oy0:
                layer[oy0 - ry0 : oy1 - ry0, ox0 - rx0 : ox1 - rx0] -= sh[
                    oy0 - sy : oy1 - sy, ox0 - sx : ox1 - sx
                ]
            roi = bg[ry0:ry1, rx0:rx1].astype(np.float32)
            bg[ry0:ry1, rx0:rx1] = np.clip(roi * layer[..., None], 0, 255).astype(np.uint8)
        _alpha_composite(bg, card, x, y)
        return bg, (x, y, x + cw, y + ch)

    def _crop_jitter(self, canvas: np.ndarray, bbox: Tuple[int, int, int, int], rng: np.random.Generator, strength: float) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        bw, bh = max(4, x1 - x0), max(4, y1 - y0)
        # YOLO 框 ±10% 平移 + ±12% 缩放抖动
        s = min(1.5, strength)
        cw = bw * float(rng.uniform(1.0 - 0.10 * s, 1.0 + 0.14 * s))
        ch = bh * float(rng.uniform(1.0 - 0.10 * s, 1.0 + 0.14 * s))
        cx = (x0 + x1) / 2.0 + float(rng.uniform(-0.10, 0.10)) * bw * s
        cy = (y0 + y1) / 2.0 + float(rng.uniform(-0.10, 0.10)) * bh * s
        cx0 = int(round(cx - cw / 2.0))
        cy0 = int(round(cy - ch / 2.0))
        cx1 = int(round(cx + cw / 2.0))
        cy1 = int(round(cy + ch / 2.0))
        H, W = canvas.shape[:2]
        pad_l = max(0, -cx0)
        pad_t = max(0, -cy0)
        pad_r = max(0, cx1 - W)
        pad_b = max(0, cy1 - H)
        if pad_l or pad_t or pad_r or pad_b:
            canvas = cv2.copyMakeBorder(canvas, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
            cx0 += pad_l
            cx1 += pad_l
            cy0 += pad_t
            cy1 += pad_t
        crop = canvas[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            crop = canvas
        return crop

    def _screen_overlay(self, img: np.ndarray, rng: np.random.Generator, strength: float, force: bool = False) -> np.ndarray:
        h, w = img.shape[:2]
        out = img
        do_banner = force or (rng.random() < min(0.95, 0.5 * strength))
        if do_banner:
            bh = int(round(h * rng.uniform(0.10, 0.30)))
            by = int(np.clip(rng.uniform(-0.10, 0.85) * h, -bh // 2, h - bh // 2))
            color = np.array(_BANNER_COLORS[int(rng.integers(0, len(_BANNER_COLORS)))], dtype=np.float32)
            y0 = max(0, by - bh)
            y1 = min(h, by + 2 * bh)
            if y1 > y0:
                yy = np.arange(y0, y1, dtype=np.float32).reshape(-1, 1)
                center = by + bh / 2.0
                prof = np.exp(-0.5 * ((yy - center) / max(1.0, bh * 0.42)) ** 2)
                alpha = (prof * float(rng.uniform(0.16, 0.50)))[..., None]
                band = out[y0:y1].astype(np.float32)
                out[y0:y1] = np.clip(band * (1.0 - alpha) + color.reshape(1, 1, 3) * alpha, 0, 255).astype(np.uint8)
                # 斜向高光条 (只在横幅带内绘制, 大幅降低全图浮点开销)
                for _ in range(int(rng.integers(1, 4))):
                    yy0 = int(rng.integers(y0, max(y0 + 1, y1)))
                    x0 = int(rng.integers(-w // 3, w // 2))
                    ang = float(rng.uniform(-0.9, 0.9))
                    length = int(w * rng.uniform(0.5, 1.4))
                    x1 = int(x0 + length * math.cos(ang))
                    y2 = int(yy0 + length * math.sin(ang))
                    layer = np.zeros((y1 - y0, w), dtype=np.uint8)
                    cv2.line(layer, (x0, yy0 - y0), (x1, y2 - y0), 255, max(1, int(h * rng.uniform(0.01, 0.035))), cv2.LINE_AA)
                    layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=2.0, sigmaY=2.0)
                    a = float(rng.uniform(0.10, 0.30))
                    band2 = out[y0:y1].astype(np.float32)
                    out[y0:y1] = np.clip(band2 * (1.0 - (layer[..., None].astype(np.float32) / 255.0) * a) + 255.0 * (layer[..., None].astype(np.float32) / 255.0) * a, 0, 255).astype(np.uint8)
        if rng.random() < min(0.9, 0.35 * strength):
            gh, gw = max(8, h // 4), max(8, w // 4)
            gy = float(rng.uniform(0.15, 0.9)) * gh
            gx = float(rng.uniform(0.1, 0.9)) * gw
            rad = float(rng.uniform(0.25, 0.65)) * max(gh, gw)
            yy = np.arange(gh, dtype=np.float32).reshape(-1, 1, 1)
            xx = np.arange(gw, dtype=np.float32).reshape(1, -1, 1)
            d = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
            prof = np.clip(1.0 - d / rad, 0.0, 1.0) ** 2
            color = np.array(_BANNER_COLORS[int(rng.integers(0, len(_BANNER_COLORS)))], dtype=np.float32).reshape(1, 1, 3)
            a = (cv2.resize(prof[..., 0], (w, h), interpolation=cv2.INTER_LINEAR) * float(rng.uniform(0.05, 0.22)))[..., None]
            out = np.clip(out.astype(np.float32) * (1.0 - a) + color * a, 0, 255).astype(np.uint8)
        if rng.random() < 0.30 * min(1.5, strength):
            # 细网格 / 战斗特效线条
            grid = np.zeros((h, w), dtype=np.uint8)
            step = int(rng.integers(24, 90))
            for gx in range(0, w, step):
                cv2.line(grid, (gx, 0), (gx, h), 255, 1, cv2.LINE_AA)
            for gy in range(0, h, step):
                cv2.line(grid, (0, gy), (w, gy), 255, 1, cv2.LINE_AA)
            a = (float(rng.uniform(0.02, 0.06)) / 255.0)
            g = grid[..., None].astype(np.float32) * a
            out = np.clip(out.astype(np.float32) * (1.0 - g) + 220.0 * g, 0, 255).astype(np.uint8)
        return out

    def _degrade(self, img: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
        h, w = img.shape[:2]
        s = min(1.6, max(0.0, strength))
        # 1) 分辨率退化 (模拟 720p/1080p/2K/4K 下槽位实际像素量)
        lo = 150.0 - 72.0 * min(1.0, s)
        hi = 320.0 - 120.0 * min(1.0, s)
        short = float(rng.uniform(lo, hi))
        scale = short / float(min(h, w))
        if scale < 0.98:
            small = cv2.resize(img, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
            img = small
        # 2) JPEG 压缩
        if rng.random() < min(0.95, 0.75 * s):
            q = int(rng.integers(38, 93))
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        # 3) 模糊 (对焦/压缩模糊)
        if rng.random() < min(0.9, 0.35 * s):
            sigma = float(rng.uniform(0.3, 1.4))
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        # 4) 色彩/色温/亮度扰动
        img = _jitter_color(img, rng, gain=min(1.5, 0.5 + 0.6 * s))
        # 5) 噪声
        if rng.random() < 0.45:
            sigma = float(rng.uniform(1.0, 6.0))
            img = np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
        # 6) Cutout / 随机擦除 (正则化)
        if rng.random() < 0.30:
            eh = int(h * rng.uniform(0.08, 0.22))
            ew = int(w * rng.uniform(0.08, 0.22))
            ex = int(rng.integers(0, max(1, w - ew)))
            ey = int(rng.integers(0, max(1, h - eh)))
            fill = int(rng.integers(0, 60)) if rng.random() < 0.5 else 235
            img[ey : ey + eh, ex : ex + ew] = np.clip(
                img[ey : ey + eh, ex : ex + ew].astype(np.int16) * 0.25 + fill * 0.75, 0, 255
            ).astype(np.uint8)
        return img


    # ---------------- 对外采样入口 ----------------
    def sample_ex(
        self,
        cls,
        rng: np.random.Generator,
        strength: float = 1.0,
        force_stars: Optional[int] = None,
        force_banner: bool = False,
        force_badge: bool = False,
        force_warp: bool = False,
        view=None,
    ) -> np.ndarray:
        """合成一张 192x192 (或 size) 的 RGB 训练/压测样本。"""
        if view is None:
            view = self._pick_view(cls, rng, allow_heldout=self.allow_heldout)
        if view is None:
            img = np.full((64, 64, 3), 32, dtype=np.uint8)
        else:
            card = self._compose_card(view, cls, rng, strength)
            if force_badge:
                card = self._apply_corner_badges(card, rng, 2.0, force=True)
            if force_stars is not None:
                card = self._apply_stars(card, rng, strength, force_n=int(force_stars))
            card = self._warp_card(card, rng, strength, force=force_warp)
            canvas, bbox = self._paste_on_bg(card, rng, strength)
            img = self._crop_jitter(canvas, bbox, rng, strength)
        img = self._screen_overlay(img, rng, strength, force=force_banner)
        img = self._degrade(img, rng, strength)
        return cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def sample(self, cls, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
        return self.sample_ex(cls, rng, strength=strength)

    def sample_empty_crop(self, rng: np.random.Generator, size: int = 64, strength: float = 1.0) -> np.ndarray:
        """生成 64x64 空槽正样本 (真实 empty*.png 槽位截切 + 纯棋盘背景 + 半透明特效干扰)。"""
        if self._empty_views and rng.random() < 0.78:
            v = self._empty_views[int(rng.integers(0, len(self._empty_views)))]
            art = self._load(v.path)
            if art is not None and art.size > 0:
                base_h = int(round(rng.uniform(160, 220)))
                aspect = art.shape[1] / float(max(1, art.shape[0]))
                card_w = max(32, int(round(base_h * float(np.clip(aspect, 0.62, 1.15)))))
                card = _fit_cover(art, card_w, base_h)
                card[..., 3] = 255
                card = self._warp_card(card, rng, strength * 0.7)
                canvas, bbox = self._paste_on_bg(card, rng, strength)
                img = self._crop_jitter(canvas, bbox, rng, strength)
            else:
                img = self._background(rng, (128, 128))
        else:
            img = self._background(rng, (128, 128))
        img = self._screen_overlay(img, rng, strength * 0.8)
        img = self._degrade(img, rng, strength)
        return cv2.resize(img, (int(size), int(size)), interpolation=cv2.INTER_AREA)


def _jitter_color(img: np.ndarray, rng: np.random.Generator, gain: float = 1.0) -> np.ndarray:
    """亮度/对比度/饱和度/色温/伽马 联合扰动。"""
    out = img.astype(np.float32)
    alpha = float(rng.uniform(1.0 - 0.18 * gain, 1.0 + 0.18 * gain))
    beta = float(rng.uniform(-20, 20) * min(1.0, gain))
    out = out * alpha + beta
    # 色温 (RGB 通道独立增益)
    temp = rng.normal(0.0, 0.05 * gain, 3).astype(np.float32)
    out = out * (1.0 + temp.reshape(1, 1, 3))
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    hsv = hsv.astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(1.0 - 0.22 * gain, 1.0 + 0.22 * gain)), 0, 255)
    hsv[..., 0] = np.mod(hsv[..., 0] + float(rng.uniform(-6, 6) * gain), 180.0)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.random() < 0.35:
        gamma = float(rng.uniform(0.82, 1.22))
        lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
    return out


def _rounded_corners(rgba: np.ndarray, radius: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    mask = _rounded_mask(h, w, radius).astype(np.float32) / 255.0
    out = rgba.copy()
    out[..., 3] = (out[..., 3].astype(np.float32) * mask).astype(np.uint8)
    return out


def preprocess_rgb(img_rgb: np.ndarray, size: int) -> np.ndarray:
    """RGB uint8 -> CHW float32 (ImageNet 归一化), 与 metric_engine 的缩放语义一致。"""
    if img_rgb.shape[0] != size or img_rgb.shape[1] != size:
        interp = cv2.INTER_AREA if img_rgb.shape[0] > size else cv2.INTER_LINEAR
        img_rgb = cv2.resize(img_rgb, (size, size), interpolation=interp)
    x = img_rgb.astype(np.float32) * (1.0 / 255.0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class SyntheticSlotDataset:
    """无限流式合成数据集 (torch Dataset 兼容)。"""

    def __init__(
        self,
        taxonomy: Taxonomy,
        num_samples: int,
        size: int = 192,
        strength: float = 1.0,
        seed: int = 1234,
        allow_heldout: bool = False,
        mixup_prob: float = 0.12,
    ):
        self.tax = taxonomy
        self.num_samples = int(num_samples)
        self.size = int(size)
        self.strength = float(strength)
        self.seed = int(seed)
        self.mixup_prob = float(mixup_prob)
        self.randomizer = SlotRandomizer(taxonomy, size=size, cache_size=96, allow_heldout=allow_heldout)
        self._rng: Optional[np.random.Generator] = None
        self._worker_id: int = -1

    def __len__(self) -> int:
        return self.num_samples

    def _get_rng(self) -> np.random.Generator:
        try:
            import torch.utils.data as tud

            info = tud.get_worker_info()
            wid = info.id if info is not None else 0
        except Exception:
            wid = 0
        if self._rng is None or self._worker_id != wid:
            self._rng = np.random.default_rng(self.seed + 7919 * wid)
            self._worker_id = wid
        return self._rng

    def __getitem__(self, idx: int):
        rng = self._get_rng()
        cls = self.tax.classes[int(idx) % self.tax.num_classes]
        img = self.randomizer.sample(cls, rng, strength=self.strength)
        if self.mixup_prob > 0 and rng.random() < self.mixup_prob and len(cls.views) > 1:
            # 同类内 Mixup: 保持标签干净, 只做外观正则
            img2 = self.randomizer.sample(cls, rng, strength=self.strength)
            a = float(rng.uniform(0.15, 0.40))
            img = np.clip(img.astype(np.float32) * (1 - a) + img2.astype(np.float32) * a, 0, 255).astype(np.uint8)
        x = preprocess_rgb(img, self.size)
        return x, int(cls.index)


def build_heldout_set(taxonomy: Taxonomy, size: int, seed: int = 999, strength: float = 0.25):
    """真实留出视角验证集: 每个类的 _v2 变体 (训练完全不使用)。"""
    rng = np.random.default_rng(seed)
    rz = SlotRandomizer(taxonomy, size=size, allow_heldout=True)
    xs, ys, codes = [], [], []
    for cls in taxonomy.classes:
        for view in cls.views:
            if not view.heldout:
                continue
            img = rz.sample_ex(cls, rng, strength=strength, force_stars=None, view=view)
            xs.append(preprocess_rgb(img, size))
            ys.append(int(cls.index))
            codes.append(cls.code)
    if not xs:
        return np.zeros((0, 3, size, size), dtype=np.float32), np.zeros((0,), dtype=np.int64), []
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64), codes


def build_stress_set(
    taxonomy: Taxonomy,
    size: int,
    n_per_class: int = 6,
    seed: int = 4242,
    strength: float = 1.6,
    extreme: bool = True,
):
    """极端合成压测集: 强制透视斜切 + 3★ 换星 + 绿拇指角标 + 半透明横幅遮挡。"""
    rng = np.random.default_rng(seed)
    rz = SlotRandomizer(taxonomy, size=size, allow_heldout=False)
    xs, ys = [], []
    for cls in taxonomy.classes:
        for k in range(n_per_class):
            force_stars = 3 if (extreme and k % 2 == 0) else None
            img = rz.sample_ex(
                cls,
                rng,
                strength=strength,
                force_stars=force_stars,
                force_banner=extreme,
                force_badge=extreme,
                force_warp=extreme,
            )
            xs.append(preprocess_rgb(img, size))
            ys.append(int(cls.index))
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def build_stress_images(
    taxonomy: Taxonomy,
    size: int,
    n_per_class: int = 6,
    seed: int = 4242,
    strength: float = 1.6,
    extreme: bool = True,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """与 build_stress_set 完全同分布, 但返回 [RGB uint8] 原始图列表 (供多模型各自预处理)。"""
    rng = np.random.default_rng(seed)
    rz = SlotRandomizer(taxonomy, size=size, allow_heldout=False)
    imgs: List[np.ndarray] = []
    ys: List[int] = []
    for cls in taxonomy.classes:
        for k in range(n_per_class):
            force_stars = 3 if (extreme and k % 2 == 0) else None
            img = rz.sample_ex(
                cls,
                rng,
                strength=strength,
                force_stars=force_stars,
                force_banner=extreme,
                force_badge=extreme,
                force_warp=extreme,
            )
            imgs.append(img)
            ys.append(int(cls.index))
    return imgs, np.asarray(ys, dtype=np.int64)


def debug_montage(taxonomy: Taxonomy, out_path: Path, n: int = 12, seed: int = 5, strength: float = 1.3) -> None:
    """可视化合成样本 (用于人工检查增强是否过于激进)。"""
    rng = np.random.default_rng(seed)
    rz = SlotRandomizer(taxonomy, size=192)
    picks = []
    char_classes = [c for c in taxonomy.classes if c.category == "characters"]
    item_classes = [c for c in taxonomy.classes if c.category == "items"]
    pool = char_classes[: max(1, n // 2)] + item_classes[: max(1, n - n // 2)]
    for cls in pool[:n]:
        picks.append((cls, rz.sample(cls, rng, strength=strength)))
    cols = 6
    rows = int(math.ceil(len(picks) / cols))
    cell = 192
    canvas = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
    for i, (cls, img) in enumerate(picks):
        r, c = divmod(i, cols)
        canvas[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = img
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", canvas)
    if ok:
        buf.tofile(str(out_path))

class EmptySlotDataset:
    """64x64 空槽二分类数据集 (0=非空/占用槽位, 1=空槽/纯棋盘背景)。"""

    def __init__(
        self,
        taxonomy: Taxonomy,
        num_samples: int,
        size: int = 64,
        strength: float = 1.0,
        seed: int = 20261129,
        empty_ratio: float = 0.5,
    ):
        self.tax = taxonomy
        self.num_samples = int(num_samples)
        self.size = int(size)
        self.strength = float(strength)
        self.seed = int(seed)
        self.empty_ratio = float(empty_ratio)
        self.non_empty_classes = [c for c in taxonomy.classes if c.category != EMPTY_CATEGORY]
        self.randomizer = SlotRandomizer(taxonomy, size=max(96, int(size) * 2), cache_size=96, allow_heldout=False)
        self._rng: Optional[np.random.Generator] = None
        self._worker_id: int = -1

    def __len__(self) -> int:
        return self.num_samples

    def _get_rng(self) -> np.random.Generator:
        try:
            import torch.utils.data as tud

            info = tud.get_worker_info()
            wid = info.id if info is not None else 0
        except Exception:
            wid = 0
        if self._rng is None or self._worker_id != wid:
            self._rng = np.random.default_rng(self.seed + 8191 * wid)
            self._worker_id = wid
        return self._rng

    def __getitem__(self, idx: int):
        rng = self._get_rng()
        is_empty = rng.random() < self.empty_ratio
        if is_empty or not self.non_empty_classes:
            img = self.randomizer.sample_empty_crop(rng, size=self.size, strength=self.strength)
            label = 1
        else:
            cls = self.non_empty_classes[int(rng.integers(0, len(self.non_empty_classes)))]
            img = self.randomizer.sample(cls, rng, strength=self.strength)
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            label = 0
        return preprocess_rgb(img, self.size), int(label)
