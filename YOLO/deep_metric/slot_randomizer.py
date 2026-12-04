# -*- coding: utf-8 -*-
"""deep_metric/slot_randomizer.py — Asset-Driven Domain Randomization: 星铁货币战争 S2 棋盘槽位高仿真样本合成器。"""
from __future__ import annotations

import math
from pathlib import Path; from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from deep_metric import arcface_taxonomy as _tax
except ImportError: import arcface_taxonomy as _tax

# 再导出账本路径常量与工具 (Taxonomy/imread_unicode 等保持模块级可见)
ASSETS_DIR, EMPTY_CATEGORY, GALLERY_DIR, MODELS_DIR, PROJECT_ROOT = (
    _tax.ASSETS_DIR, _tax.EMPTY_CATEGORY, _tax.GALLERY_DIR, _tax.MODELS_DIR, _tax.PROJECT_ROOT)
Taxonomy, WorkerSeededRng = _tax.Taxonomy, _tax.WorkerSeededRng
collect_empty_views, imread_unicode, resolve_view_path = (
    _tax.collect_empty_views, _tax.imread_unicode, _tax.resolve_view_path)
try:
    from deep_metric.paths import APP_DIR
except ImportError: from paths import APP_DIR
try: from deep_metric.preprocess import resize_slot_rgb
except ImportError: from preprocess import resize_slot_rgb

STAR_DIR = APP_DIR / "assets" / "templates" / "stars"
BOARD_BG_DIR = ASSETS_DIR / "board_bg"
# ImageNet 归一化 (与 metric_engine.py 完全一致, 保证与旧链路可对比)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# 游戏内常见底色 (深靛蓝/紫罗兰棋盘 + 稀有度边框)
_BOARD_PALETTE = [((28, 24, 58), (52, 44, 92)), ((22, 20, 46), (44, 38, 78)), ((36, 30, 66), (64, 52, 110)),
                  ((18, 26, 52), (36, 52, 96)), ((44, 26, 64), (78, 46, 104))]
_RARITY_BORDER = [(255, 226, 140), (216, 168, 255), (150, 200, 255), (150, 236, 190)]
_BANNER_COLORS = [(255, 236, 150), (255, 210, 120), (150, 244, 255), (120, 220, 255)]

def to_rgba(img: np.ndarray) -> np.ndarray:
    """统一转 RGBA (本模块内部一律使用 RGB 通道序)。"""; img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img; return cv2.cvtColor(img, cv2.COLOR_RGB2RGBA) if img.shape[2] == 3 else img

def imread_rgba(path: Path) -> Optional[np.ndarray]:
    """读取图像并统一为 RGB 通道序的 RGBA。"""; img = imread_unicode(path)
    if img is None: return None
    if img.ndim == 2: return cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
    code = {3: cv2.COLOR_BGR2RGBA, 4: cv2.COLOR_BGRA2RGBA}.get(int(img.shape[2])); return cv2.cvtColor(img, code) if code else None

def _linear_gradient(h: int, w: int, c0, c1, angle: float = 90.0) -> np.ndarray:
    """生成线性渐变底图 (RGB float32)。"""; yy = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(h, 1, 1); xx = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, w, 1); rad = math.radians(angle)
    t = np.clip(yy * math.sin(rad) + xx * math.cos(rad), 0.0, 1.0); return (np.array(c0, np.float32).reshape(1, 1, 3) * (1.0 - t) + np.array(c1, np.float32).reshape(1, 1, 3) * t).astype(np.float32)

def _rounded_mask(h: int, w: int, radius: int) -> np.ndarray:
    """圆角矩形掩码 (uint8 0/255)。"""; mask = np.zeros((h, w), dtype=np.uint8); r = int(max(1, min(radius, min(h, w) // 2))); cv2.rectangle(mask, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)): cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask

def _fit(img: np.ndarray, w: int, h: int, contain: bool = False) -> np.ndarray:
    """等比缩放: contain=True 完整放入(补透明边), 否则铺满目标尺寸后中心裁剪。"""; ih, iw = img.shape[:2]
    if ih <= 0 or iw <= 0: return np.zeros((h, w, img.shape[2] if img.ndim == 3 else 3), dtype=np.uint8)
    scale = (min if contain else max)(w / float(iw), h / float(ih)); nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    if contain: canvas = np.zeros((h, w, resized.shape[2]), dtype=np.uint8); canvas[(h - nh) // 2:(h - nh) // 2 + nh, (w - nw) // 2:(w - nw) // 2 + nw] = resized; return canvas
    x0, y0 = max(0, (nw - w) // 2), max(0, (nh - h) // 2); return resized[y0:y0 + h, x0:x0 + w]

def _alpha_composite(dst_rgb: np.ndarray, src_rgba: np.ndarray, x: int, y: int, alpha_mul: float = 1.0) -> None:
    """把 RGBA 贴到 RGB 画布上 (原地, 自动裁剪)。"""; sh, sw = src_rgba.shape[:2]; dh, dw = dst_rgb.shape[:2]; x0, y0, x1, y1 = max(0, x), max(0, y), min(dw, x + sw), min(dh, y + sh)
    if x1 <= x0 or y1 <= y0: return
    patch = src_rgba[y0 - y:y0 - y + (y1 - y0), x0 - x:x0 - x + (x1 - x0)].astype(np.float32); a = (patch[..., 3:4] / 255.0) * float(alpha_mul)
    roi = dst_rgb[y0:y1, x0:x1, :3].astype(np.float32); dst_rgb[y0:y1, x0:x1, :3] = (roi * (1.0 - a) + patch[..., :3] * a).astype(np.uint8)
    if dst_rgb.shape[2] == 4: dst_rgb[y0:y1, x0:x1, 3] = 255

def _rotate_rgba(img: np.ndarray, angle: float) -> np.ndarray:
    """绕中心旋转并自动扩边 (RGBA)。"""
    if abs(angle) < 0.05: return img
    h, w = img.shape[:2]; diag = int(math.ceil(math.hypot(h, w))) + 2; canvas = np.zeros((diag, diag, 4), dtype=np.uint8); oy, ox = (diag - h) // 2, (diag - w) // 2
    canvas[oy:oy + h, ox:ox + w] = img; m = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle, 1.0)
    return cv2.warpAffine(canvas, m, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))

def _draw_thumb_badge(rng: np.random.Generator, d: int) -> np.ndarray:
    """绘制左上角绿色推荐大拇指角标 (RGBA, 4x 超采样抗锯齿)。"""; S = max(12, int(d)) * 4; img = np.zeros((S, S, 4), dtype=np.uint8); cx = cy = S // 2
    r = int(S * 0.48); cv2.circle(img, (cx, cy), r, (56, 208, 160, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(r * 0.90), (86, 232, 186, 255), -1, lineType=cv2.LINE_AA); cv2.circle(img, (cx, cy), int(r * 0.86), (110, 246, 208, 255), -1, lineType=cv2.LINE_AA)
    poly = np.array([(0.38, 0.48), (0.42, 0.31), (0.47, 0.26), (0.55, 0.27), (0.60, 0.33), (0.60, 0.47),
                     (0.72, 0.47), (0.75, 0.53), (0.74, 0.74), (0.70, 0.80), (0.40, 0.80), (0.38, 0.74)], dtype=np.float32)
    cv2.fillPoly(img, [(poly * S).astype(np.int32)], (255, 255, 255, 255), lineType=cv2.LINE_AA)
    cv2.circle(img, (int(S * 0.74), int(S * 0.24)), max(1, int(S * 0.045)), (255, 255, 255, 235), -1, cv2.LINE_AA)
    cv2.circle(img, (int(S * 0.80), int(S * 0.30)), max(1, int(S * 0.025)), (255, 255, 255, 200), -1, cv2.LINE_AA); out = cv2.resize(img, (int(d), int(d)), interpolation=cv2.INTER_AREA)
    return _rotate_rgba(out, float(rng.uniform(-12, 12))) if rng.random() < 0.5 else out

def _jitter_color(img: np.ndarray, rng: np.random.Generator, gain: float = 1.0) -> np.ndarray:
    """亮度/对比度/饱和度/色温/伽马 联合扰动。"""; out = img.astype(np.float32) * float(rng.uniform(1.0 - 0.18 * gain, 1.0 + 0.18 * gain))
    out = out + float(rng.uniform(-20, 20) * min(1.0, gain)); out = out * (1.0 + rng.normal(0.0, 0.05 * gain, 3).astype(np.float32).reshape(1, 1, 3))
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(1.0 - 0.22 * gain, 1.0 + 0.22 * gain)), 0, 255); hsv[..., 0] = np.mod(hsv[..., 0] + float(rng.uniform(-6, 6) * gain), 180.0)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.random() < 0.35: out = cv2.LUT(out, np.clip(((np.arange(256) / 255.0) ** float(rng.uniform(0.82, 1.22))) * 255.0, 0, 255).astype(np.uint8))
    return out

def _rounded_corners(rgba: np.ndarray, radius: int) -> np.ndarray:
    """按半径把 RGBA 四角透明度抹圆。"""; out = rgba.copy(); out[..., 3] = (out[..., 3].astype(np.float32) * (_rounded_mask(*rgba.shape[:2], radius).astype(np.float32) / 255.0)).astype(np.uint8); return out

class SlotRandomizer:
    """把 gallery/官方立绘资产合成为"真机棋盘槽位"风格样本。"""

    #: 各视角采样权重 (训练)
    VIEW_WEIGHTS = {"char_low": 0.40, "char_high": 0.22, "portrait": 0.24, "skin": 0.14, "item": 0.62,
                    "equip_icon": 0.38, "empty": 1.0, "partner": 1.0, "special": 1.0}

    def __init__(self, taxonomy: Taxonomy, size: int = 192, cache_size: int = 160, allow_heldout: bool = False):
        self.tax, self.size, self.allow_heldout = taxonomy, int(size), bool(allow_heldout); self._cache: Dict[str, np.ndarray] = {}
        self._cache_order: List[str] = []; self._cache_size = int(cache_size); self._star_tpl = {n: im for n in (1, 2, 3, 4) if (im := imread_rgba(STAR_DIR / f"star_{n}.png")) is not None}
        self._bg_paths = sorted(BOARD_BG_DIR.glob("*.png")) if BOARD_BG_DIR.is_dir() else []; self._bg_canvases = self._build_bg_pool(int(cache_size), size=int(size))
        cls_empty = [v for c in taxonomy.classes if c.category == EMPTY_CATEGORY for v in c.views]
        self._empty_views = cls_empty or list(getattr(taxonomy, "empty_views", None) or []) or collect_empty_views(GALLERY_DIR)

    def _load(self, rel_path: str) -> Optional[np.ndarray]:
        cached = self._cache.get(rel_path)
        if cached is not None: return cached
        img = imread_rgba(resolve_view_path(rel_path))
        if img is None: return None
        if len(self._cache_order) >= self._cache_size: self._cache.pop(self._cache_order.pop(0), None)
        self._cache[rel_path] = img; self._cache_order.append(rel_path); return img

    def _pick_view(self, cls, rng: np.random.Generator, allow_heldout: bool):
        views = cls.views if allow_heldout else [v for v in cls.views if not v.heldout]; views = views or cls.views
        if not views: return None
        weights = np.array([self.VIEW_WEIGHTS.get(v.kind, 0.3) for v in views], dtype=np.float64); return views[int(rng.choice(len(views), p=weights / weights.sum()))]

    def _compose_card(self, view, cls, rng: np.random.Generator, strength: float) -> np.ndarray:
        """返回 RGBA 卡片 (含星标/角标), 尚未做透视。"""; art = self._load(view.path)
        if art is None: art = np.zeros((64, 64, 4), dtype=np.uint8); art[..., :3], art[..., 3] = 60, 255
        base_h, kind = int(round(rng.uniform(214, 258))), view.kind
        if kind in ("char_low", "char_high"):
            aspect = np.clip(art.shape[1] / float(max(1, art.shape[0])) * rng.uniform(0.96, 1.04), 0.62, 1.02); card = _fit(art, int(round(base_h * float(aspect))), base_h)
            card[..., 3] = 255; return self._apply_stars(self._apply_corner_badges(card, rng, strength), rng, strength)
        if kind == "special" and float(art[..., 3].mean()) > 240.0:
            aspect = np.clip(art.shape[1] / float(max(1, art.shape[0])) * rng.uniform(0.96, 1.04), 0.62, 1.05); card = _fit(art, int(round(base_h * float(aspect))), base_h)
            card[..., 3] = 255; return card
        if kind in ("portrait", "skin"):
            card_w = int(round(base_h * float(rng.uniform(0.72, 0.86)))); bg = _linear_gradient(base_h, card_w, *_BOARD_PALETTE[int(rng.integers(0, len(_BOARD_PALETTE)))], float(rng.uniform(60, 120)))
            card = np.dstack([bg.astype(np.uint8), np.full((base_h, card_w), 255, dtype=np.uint8)]); inset = max(2, int(round(min(base_h, card_w) * rng.uniform(0.02, 0.05))))
            inner_w, inner_h = max(8, card_w - 2 * inset), max(8, base_h - 2 * inset); _alpha_composite(card, _fit(art, inner_w, inner_h), inset, inset)
            border = _RARITY_BORDER[int(rng.integers(0, len(_RARITY_BORDER)))]; edge = cv2.morphologyEx(_rounded_mask(inner_h, inner_w, int(min(inner_w, inner_h) * 0.10)),
                                    cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            roi, sel = card[inset:inset + inner_h, inset:inset + inner_w], edge > 0
            if sel.any(): px = roi[sel].astype(np.float32); px[:, :3] = px[:, :3] * 0.25 + np.array(border, np.float32) * 0.75; roi[sel] = px.astype(np.uint8)
            return self._apply_stars(self._apply_corner_badges(card, rng, strength), rng, strength)
        # items / partners 统一按图标卡处理
        side = int(round(base_h * rng.uniform(0.62, 0.78)))
        bg = _linear_gradient(side, side, *_BOARD_PALETTE[int(rng.integers(0, len(_BOARD_PALETTE)))], float(rng.uniform(30, 150)))
        card = np.dstack([bg.astype(np.uint8), np.full((side, side), 255, dtype=np.uint8)]); inset = max(2, int(round(side * rng.uniform(0.05, 0.10))))
        _alpha_composite(card, _fit(art, side - 2 * inset, side - 2 * inset, contain=True), inset, inset); border = _RARITY_BORDER[int(rng.integers(0, len(_RARITY_BORDER)))]
        thickness = max(2, int(round(side * 0.035))); cv2.rectangle(card, (thickness // 2, thickness // 2), (side - 1 - thickness // 2, side - 1 - thickness // 2),
                      tuple(int(v) for v in border) + (255,), thickness, lineType=cv2.LINE_AA)
        return _rounded_corners(card, int(side * 0.12)) if rng.random() < 0.35 * strength else card

    def _apply_corner_badges(self, card: np.ndarray, rng: np.random.Generator, strength: float, force: bool = False) -> np.ndarray:
        """右上角白色装备角标 + 左上角绿色推荐角标。"""; h, w = card.shape[:2]
        if force or rng.random() < 0.55 * min(2.0, strength):
            sq = int(round(min(h, w) * rng.uniform(0.16, 0.26))); badge = np.zeros((sq, sq, 4), dtype=np.uint8); badge[..., :3] = 255 if rng.random() < 0.5 else 232; badge[..., 3] = 255
            inner, off = int(sq * 0.55), (sq - int(sq * 0.55)) // 2; badge[off:off + inner, off:off + inner, :3] = 20; _alpha_composite(card, badge, w - sq - int(round(w * rng.uniform(0.01, 0.05))),
                             int(round(h * rng.uniform(0.02, 0.12))), float(rng.uniform(0.85, 1.0)))
        if force or rng.random() < 0.42 * min(2.0, strength):
            d = int(round(min(h, w) * rng.uniform(0.18, 0.30))); _alpha_composite(card, _draw_thumb_badge(rng, d), int(round(w * rng.uniform(0.02, 0.10))),
                             int(round(h * rng.uniform(0.02, 0.12))), float(rng.uniform(0.85, 1.0)))
        return card

    def _apply_stars(self, card: np.ndarray, rng: np.random.Generator, strength: float, force_n: Optional[int] = None) -> np.ndarray:
        """底部居中叠加真实 1~4 星透明星标 (先抹掉原星标带, 再贴模板)。"""
        if not self._star_tpl: return card
        h, w = card.shape[:2]; n = int(np.clip(int(force_n) if force_n else int(rng.choice([1, 2, 3, 4], p=[0.25, 0.30, 0.25, 0.20])), 1, 4))
        band_h = max(8, int(round(h * rng.uniform(0.10, 0.17)))); y0 = int(np.clip(h - band_h - int(round(h * rng.uniform(0.0, 0.03))), max(4, h // 2), h - band_h))
        if rng.random() < 0.70 * min(1.6, strength):
            src = card[max(0, y0 - 2 * band_h):y0]
            if src.shape[0] >= 3: card[y0:y0 + band_h, :, :3] = cv2.resize(src, (w, band_h), interpolation=cv2.INTER_LINEAR)[..., :3]
        tpl = self._star_tpl[n]; target_h = max(7, int(round(band_h * rng.uniform(0.72, 1.12))))
        k = target_h / float(tpl.shape[0]); tpl_r = cv2.resize(tpl, (max(2, int(round(tpl.shape[1] * k))), target_h), interpolation=cv2.INTER_AREA)
        if tpl_r.shape[1] > int(w * 0.92):
            k2 = (w * 0.92) / float(tpl_r.shape[1]); tpl_r = cv2.resize(tpl_r, (max(2, int(round(tpl_r.shape[1] * k2))), max(2, int(round(target_h * k2)))),
                               interpolation=cv2.INTER_AREA)
        x = int(round((w - tpl_r.shape[1]) / 2.0 + rng.uniform(-0.03, 0.03) * w))
        y = int(np.clip(y0 + (band_h - tpl_r.shape[0]) // 2, 0, h - tpl_r.shape[0])); _alpha_composite(card, tpl_r, x, y, float(rng.uniform(0.80, 1.0))); return card

    # ---------------- 透视 / 背景 / 裁切 / 屏幕特效 / 退化 ----------------
    def _warp_card(self, card: np.ndarray, rng: np.random.Generator, strength: float, force: bool = False) -> np.ndarray:
        """3D 透视梯形畸变 (keystone ±12°) + 轻微旋转。"""; h, w = card.shape[:2]
        if force or rng.random() < min(0.95, 0.55 * strength):
            k = h * math.tan(math.radians(float(rng.uniform(-12.0, 12.0)) * min(1.0, strength))) * 0.5; jx, jy = w * 0.025, h * 0.02; dst = np.array([[k + rng.uniform(-jx, jx), rng.uniform(-jy, jy)],
                            [w - 1.0 - k + rng.uniform(-jx, jx), rng.uniform(-jy, jy)],
                            [w - 1.0 - k + rng.uniform(-jx, jx), h - 1.0 + rng.uniform(-jy, jy)],
                            [k + rng.uniform(-jx, jx), h - 1.0 + rng.uniform(-jy, jy)]], dtype=np.float32)
            src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            m = cv2.getPerspectiveTransform(src, dst); corners = cv2.perspectiveTransform(src.reshape(1, -1, 2), m).reshape(-1, 2)
            minx, miny = float(np.floor(corners[:, 0].min())), float(np.floor(corners[:, 1].min())); pad = 4; m[0, 2] -= minx - pad; m[1, 2] -= miny - pad
            out_w = int(float(np.ceil(corners[:, 0].max())) - minx + 2 * pad); out_h = int(float(np.ceil(corners[:, 1].max())) - miny + 2 * pad)
            card = cv2.warpPerspective(card, m, (out_w, out_h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        if rng.random() < min(0.8, 0.35 * strength):
            card = _rotate_rgba(card, float(rng.uniform(-4.0, 4.0)) * strength)
        return card

    def _build_bg_pool(self, n: int, size: int) -> List[np.ndarray]:
        """预渲染真实棋盘背景画布缓存 (避免每次双线性放大 320px 补丁)。"""; side = max(384, size * 2); canvases: List[np.ndarray] = []
        if self._bg_paths:
            picks = np.random.default_rng(20261128).choice(len(self._bg_paths), size=min(len(self._bg_paths), max(8, n // 8)), replace=False)
            for i in picks:
                img = imread_rgba(self._bg_paths[int(i)])
                if img is not None: canvases.append(cv2.resize(img[..., :3], (side, side), interpolation=cv2.INTER_LINEAR))
        for i in range(6): c0, c1 = _BOARD_PALETTE[i % len(_BOARD_PALETTE)]; canvases.append(_linear_gradient(side, side, c0, c1, 20.0 + 30.0 * i).astype(np.uint8))
        return canvases

    def _background(self, rng: np.random.Generator, size: Tuple[int, int]) -> np.ndarray:
        """真实棋盘背景随机裁切 (无素材时退化到纯色棋盘底)。"""; H, W = size
        if not self._bg_canvases: return np.full((H, W, 3), 34, dtype=np.uint8)
        bg = self._bg_canvases[int(rng.integers(0, len(self._bg_canvases)))]; bh, bw = bg.shape[:2]
        if bh >= H and bw >= W: ox, oy = int(rng.integers(0, bw - W + 1)), int(rng.integers(0, bh - H + 1)); out = bg[oy:oy + H, ox:ox + W].copy()
        else:
            big = cv2.resize(bg, (max(W, bw), max(H, bh)), interpolation=cv2.INTER_LINEAR); ox = int(rng.integers(0, max(1, big.shape[1] - W)))
            oy = int(rng.integers(0, max(1, big.shape[0] - H))); out = big[oy:oy + H, ox:ox + W].copy()
        if rng.random() < 0.5: out = np.clip(out.astype(np.float32) * float(rng.uniform(0.85, 1.12)) + rng.uniform(-8, 8), 0, 255).astype(np.uint8)
        return out

    def _paste_on_bg(self, card: np.ndarray, rng: np.random.Generator, strength: float) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """把卡片带投影贴到棋盘背景上, 返回 (画布, bbox)。"""; ch, cw = card.shape[:2]; canvas = int(round(max(ch, cw) * rng.uniform(1.30, 1.60))); bg = self._background(rng, (canvas, canvas))
        x = int(round(max(0, canvas - cw) * float(rng.uniform(0.25, 0.75)))); y = int(round(max(0, canvas - ch) * float(rng.uniform(0.22, 0.78))))
        sx, sy = x + int(rng.integers(2, 6)), y + int(rng.integers(3, 8)); pad = 8; rx0, ry0 = max(0, sx - pad), max(0, sy - pad); rx1, ry1 = min(canvas, sx + cw + pad), min(canvas, sy + ch + pad)
        if rx1 > rx0 and ry1 > ry0:
            sh = cv2.GaussianBlur(card[..., 3].astype(np.float32), (0, 0), sigmaX=3.0, sigmaY=3.0) * 0.55; layer = np.ones((ry1 - ry0, rx1 - rx0), dtype=np.float32)
            ox0, oy0 = max(rx0, sx), max(ry0, sy); ox1, oy1 = min(rx1, sx + cw), min(ry1, sy + ch)
            if ox1 > ox0 and oy1 > oy0: layer[oy0 - ry0:oy1 - ry0, ox0 - rx0:ox1 - rx0] -= sh[oy0 - sy:oy1 - sy, ox0 - sx:ox1 - sx]
            bg[ry0:ry1, rx0:rx1] = np.clip(bg[ry0:ry1, rx0:rx1].astype(np.float32) * layer[..., None], 0, 255).astype(np.uint8)
        _alpha_composite(bg, card, x, y); return bg, (x, y, x + cw, y + ch)

    def _crop_jitter(self, canvas: np.ndarray, bbox: Tuple[int, int, int, int], rng: np.random.Generator, strength: float) -> np.ndarray:
        """YOLO 框 ±10% 平移 + ±12% 缩放抖动 (越界镜像补边)。"""; x0, y0, x1, y1 = bbox; bw, bh = max(4, x1 - x0), max(4, y1 - y0); s = min(1.5, strength)
        cw = bw * float(rng.uniform(1.0 - 0.10 * s, 1.0 + 0.14 * s)); ch = bh * float(rng.uniform(1.0 - 0.10 * s, 1.0 + 0.14 * s))
        cx = (x0 + x1) / 2.0 + float(rng.uniform(-0.10, 0.10)) * bw * s; cy = (y0 + y1) / 2.0 + float(rng.uniform(-0.10, 0.10)) * bh * s
        cx0, cy0 = int(round(cx - cw / 2.0)), int(round(cy - ch / 2.0)); cx1, cy1 = int(round(cx + cw / 2.0)), int(round(cy + ch / 2.0))
        H, W = canvas.shape[:2]; pad_l, pad_t = max(0, -cx0), max(0, -cy0); pad_r, pad_b = max(0, cx1 - W), max(0, cy1 - H)
        if pad_l or pad_t or pad_r or pad_b:
            canvas = cv2.copyMakeBorder(canvas, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101); cx0, cx1, cy0, cy1 = cx0 + pad_l, cx1 + pad_l, cy0 + pad_t, cy1 + pad_t
        crop = canvas[cy0:cy1, cx0:cx1]; return crop if crop.size else canvas

    def _screen_overlay(self, img: np.ndarray, rng: np.random.Generator, strength: float, force: bool = False) -> np.ndarray:
        """半透明青蓝/金光横幅 + 斜向高光 + 辉光 + 细网格 (备战/护盾/羁绊特效)。"""; h, w = img.shape[:2]; out = img
        if force or rng.random() < min(0.95, 0.5 * strength):
            bh = int(round(h * rng.uniform(0.10, 0.30))); by = int(np.clip(rng.uniform(-0.10, 0.85) * h, -bh // 2, h - bh // 2))
            color = np.array(_BANNER_COLORS[int(rng.integers(0, len(_BANNER_COLORS)))], dtype=np.float32); y0, y1 = max(0, by - bh), min(h, by + 2 * bh)
            if y1 > y0:
                yy = np.arange(y0, y1, dtype=np.float32).reshape(-1, 1); prof = np.exp(-0.5 * ((yy - (by + bh / 2.0)) / max(1.0, bh * 0.42)) ** 2)
                alpha = (prof * float(rng.uniform(0.16, 0.50)))[..., None]
                out[y0:y1] = np.clip(out[y0:y1].astype(np.float32) * (1.0 - alpha) + color.reshape(1, 1, 3) * alpha, 0, 255).astype(np.uint8)
                for _ in range(int(rng.integers(1, 4))):
                    yy0 = int(rng.integers(y0, max(y0 + 1, y1))); x0 = int(rng.integers(-w // 3, w // 2))
                    ang, length = float(rng.uniform(-0.9, 0.9)), int(w * rng.uniform(0.5, 1.4)); layer = np.zeros((y1 - y0, w), dtype=np.uint8)
                    cv2.line(layer, (x0, yy0 - y0), (int(x0 + length * math.cos(ang)), int(yy0 + length * math.sin(ang))), 255,
                             max(1, int(h * rng.uniform(0.01, 0.035))), cv2.LINE_AA)
                    lf = (cv2.GaussianBlur(layer, (0, 0), sigmaX=2.0, sigmaY=2.0)[..., None].astype(np.float32) / 255.0) * float(rng.uniform(0.10, 0.30))
                    out[y0:y1] = np.clip(out[y0:y1].astype(np.float32) * (1.0 - lf) + 255.0 * lf, 0, 255).astype(np.uint8)
        if rng.random() < min(0.9, 0.35 * strength):
            gh, gw = max(8, h // 4), max(8, w // 4); gy, gx = float(rng.uniform(0.15, 0.9)) * gh, float(rng.uniform(0.1, 0.9)) * gw
            rad = float(rng.uniform(0.25, 0.65)) * max(gh, gw); yy = np.arange(gh, dtype=np.float32).reshape(-1, 1, 1)
            xx = np.arange(gw, dtype=np.float32).reshape(1, -1, 1); prof = np.clip(1.0 - np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2) / rad, 0.0, 1.0) ** 2
            color = np.array(_BANNER_COLORS[int(rng.integers(0, len(_BANNER_COLORS)))], dtype=np.float32).reshape(1, 1, 3)
            a = (cv2.resize(prof[..., 0], (w, h), interpolation=cv2.INTER_LINEAR) * float(rng.uniform(0.05, 0.22)))[..., None]
            out = np.clip(out.astype(np.float32) * (1.0 - a) + color * a, 0, 255).astype(np.uint8)
        if rng.random() < 0.30 * min(1.5, strength):
            grid = np.zeros((h, w), dtype=np.uint8); step = int(rng.integers(24, 90))
            for gxx in range(0, w, step): cv2.line(grid, (gxx, 0), (gxx, h), 255, 1, cv2.LINE_AA)
            for gyy in range(0, h, step): cv2.line(grid, (0, gyy), (w, gyy), 255, 1, cv2.LINE_AA)
            g = grid[..., None].astype(np.float32) * (float(rng.uniform(0.02, 0.06)) / 255.0); out = np.clip(out.astype(np.float32) * (1.0 - g) + 220.0 * g, 0, 255).astype(np.uint8)
        return out

    def _degrade(self, img: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
        """分辨率退化 + JPEG + 模糊 + 色彩扰动 + 噪声 + Cutout。"""; h, w = img.shape[:2]
        s = min(1.6, max(0.0, strength)); scale = float(rng.uniform(150.0 - 72.0 * min(1.0, s), 320.0 - 120.0 * min(1.0, s))) / float(min(h, w))
        if scale < 0.98: img = cv2.resize(img, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        if rng.random() < min(0.95, 0.75 * s):
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(38, 93))])
            if ok: img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if rng.random() < min(0.9, 0.35 * s): sigma = float(rng.uniform(0.3, 1.4)); img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        img = _jitter_color(img, rng, gain=min(1.5, 0.5 + 0.6 * s))
        if rng.random() < 0.45: img = np.clip(img.astype(np.float32) + rng.normal(0, float(rng.uniform(1.0, 6.0)), img.shape), 0, 255).astype(np.uint8)
        if rng.random() < 0.30:
            eh, ew = int(h * rng.uniform(0.08, 0.22)), int(w * rng.uniform(0.08, 0.22)); ex, ey = int(rng.integers(0, max(1, w - ew))), int(rng.integers(0, max(1, h - eh)))
            fill = int(rng.integers(0, 60)) if rng.random() < 0.5 else 235
            img[ey:ey + eh, ex:ex + ew] = np.clip(img[ey:ey + eh, ex:ex + ew].astype(np.int16) * 0.25 + fill * 0.75, 0, 255).astype(np.uint8)
        return img

    # ---------------- 对外采样入口 ----------------
    def sample_ex(self, cls, rng: np.random.Generator, strength: float = 1.0, force_stars: Optional[int] = None,
                  force_banner: bool = False, force_badge: bool = False, force_warp: bool = False, view=None) -> np.ndarray:
        """合成一张 size x size 的 RGB 训练/压测样本。"""
        view = view if view is not None else self._pick_view(cls, rng, allow_heldout=self.allow_heldout)
        if view is None: img = np.full((64, 64, 3), 32, dtype=np.uint8)
        else:
            card = self._compose_card(view, cls, rng, strength)
            if force_badge: card = self._apply_corner_badges(card, rng, 2.0, force=True)
            if force_stars is not None: card = self._apply_stars(card, rng, strength, force_n=int(force_stars))
            canvas, bbox = self._paste_on_bg(self._warp_card(card, rng, strength, force=force_warp), rng, strength); img = self._crop_jitter(canvas, bbox, rng, strength)
        img = self._degrade(self._screen_overlay(img, rng, strength, force=force_banner), rng, strength)
        # 终态方形化统一走 preprocess.resize_slot_rgb (面积判定插值), 与推理端零偏移
        return resize_slot_rgb(img, (int(self.size), int(self.size)))

    def sample(self, cls, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
        return self.sample_ex(cls, rng, strength=strength)

    def sample_empty_crop(self, rng: np.random.Generator, size: int = 64, strength: float = 1.0) -> np.ndarray:
        """生成 size x size 空槽正样本 (真实 empty*.png 截切 + 纯棋盘背景 + 半透明特效干扰)。"""; img = None
        if self._empty_views and rng.random() < 0.78:
            art = self._load(self._empty_views[int(rng.integers(0, len(self._empty_views)))].path)
            if art is not None and art.size > 0:
                base_h = int(round(rng.uniform(160, 220))); card_w = max(32, int(round(base_h * float(np.clip(art.shape[1] / float(max(1, art.shape[0])), 0.62, 1.15)))))
                card = _fit(art, card_w, base_h); card[..., 3] = 255
                canvas, bbox = self._paste_on_bg(self._warp_card(card, rng, strength * 0.7), rng, strength); img = self._crop_jitter(canvas, bbox, rng, strength)
        img = self._background(rng, (128, 128)) if img is None else img; return resize_slot_rgb(self._degrade(self._screen_overlay(img, rng, strength * 0.8), rng, strength), (int(size), int(size)))

def preprocess_rgb(img_rgb: np.ndarray, size: int) -> np.ndarray:
    """RGB uint8 -> CHW float32 (ImageNet 归一化), 缩放语义唯一走 preprocess.resize_slot_rgb。"""; x = resize_slot_rgb(img_rgb, (int(size), int(size))).astype(np.float32) * (1.0 / 255.0)
    x = (x - np.array(IMAGENET_MEAN, np.float32).reshape(1, 1, 3)) / np.array(IMAGENET_STD, np.float32).reshape(1, 1, 3); return np.ascontiguousarray(x.transpose(2, 0, 1))

class SyntheticSlotDataset(WorkerSeededRng):
    """无限流式合成数据集 (torch Dataset 兼容, 同类内 Mixup 保持标签干净)。"""

    _rng_seed_offset = 7919

    def __init__(self, taxonomy: Taxonomy, num_samples: int, size: int = 192, strength: float = 1.0,
                 seed: int = 1234, allow_heldout: bool = False, mixup_prob: float = 0.12):
        self.tax, self.num_samples, self.size = taxonomy, int(num_samples), int(size)
        self.strength, self.seed, self.mixup_prob = float(strength), int(seed), float(mixup_prob); self.randomizer = SlotRandomizer(taxonomy, size=size, cache_size=96, allow_heldout=allow_heldout)
        self._rng: Optional[np.random.Generator] = None; self._worker_id: int = -1

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = self._get_rng(); cls = self.tax.classes[int(idx) % self.tax.num_classes]; img = self.randomizer.sample(cls, rng, strength=self.strength)
        if self.mixup_prob > 0 and rng.random() < self.mixup_prob and len(cls.views) > 1:
            img2 = self.randomizer.sample(cls, rng, strength=self.strength); a = float(rng.uniform(0.15, 0.40))
            img = np.clip(img.astype(np.float32) * (1 - a) + img2.astype(np.float32) * a, 0, 255).astype(np.uint8)
        return preprocess_rgb(img, self.size), int(cls.index)

class EmptySlotDataset(WorkerSeededRng):
    """64x64 空槽二分类数据集 (0=非空/占用槽位, 1=空槽/纯棋盘背景)。"""

    _rng_seed_offset = 8191

    def __init__(self, taxonomy: Taxonomy, num_samples: int, size: int = 64, strength: float = 1.0,
                 seed: int = 20261129, empty_ratio: float = 0.5):
        self.tax, self.num_samples, self.size = taxonomy, int(num_samples), int(size)
        self.strength, self.seed, self.empty_ratio = float(strength), int(seed), float(empty_ratio); self.non_empty_classes = [c for c in taxonomy.classes if c.category != EMPTY_CATEGORY]
        self.randomizer = SlotRandomizer(taxonomy, size=max(96, int(size) * 2), cache_size=96, allow_heldout=False); self._rng: Optional[np.random.Generator] = None; self._worker_id: int = -1

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = self._get_rng()
        if rng.random() < self.empty_ratio or not self.non_empty_classes: return preprocess_rgb(self.randomizer.sample_empty_crop(rng, size=self.size, strength=self.strength), self.size), 1
        cls = self.non_empty_classes[int(rng.integers(0, len(self.non_empty_classes)))]
        return preprocess_rgb(resize_slot_rgb(self.randomizer.sample(cls, rng, strength=self.strength), (int(self.size), int(self.size))), self.size), 0

def build_heldout_set(taxonomy: Taxonomy, size: int, seed: int = 999, strength: float = 0.25):
    """真实留出视角验证集: 每个类的 _v2 变体 (训练完全不使用)。"""; rng = np.random.default_rng(seed); rz = SlotRandomizer(taxonomy, size=size, allow_heldout=True); xs, ys, codes = [], [], []
    for cls in taxonomy.classes:
        for view in cls.views:
            if not view.heldout: continue
            xs.append(preprocess_rgb(rz.sample_ex(cls, rng, strength=strength, force_stars=None, view=view), size)); ys.append(int(cls.index)); codes.append(cls.code)
    if not xs: return np.zeros((0, 3, size, size), dtype=np.float32), np.zeros((0,), dtype=np.int64), []
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64), codes

def build_stress_images(taxonomy: Taxonomy, size: int, n_per_class: int = 6, seed: int = 4242,
                        strength: float = 1.6, extreme: bool = True) -> Tuple[List[np.ndarray], np.ndarray]:
    """极端合成压测集: 强制透视斜切 + 3★ 换星 + 绿拇指角标 + 半透明横幅遮挡 (返回 RGB uint8 原图列表)。"""
    rng = np.random.default_rng(seed); rz = SlotRandomizer(taxonomy, size=size, allow_heldout=False); imgs: List[np.ndarray] = []; ys: List[int] = []
    for cls in taxonomy.classes:
        for k in range(n_per_class):
            imgs.append(rz.sample_ex(cls, rng, strength=strength, force_stars=3 if (extreme and k % 2 == 0) else None,
                                     force_banner=extreme, force_badge=extreme, force_warp=extreme))
            ys.append(int(cls.index))
    return imgs, np.asarray(ys, dtype=np.int64)

def build_stress_set(taxonomy: Taxonomy, size: int, n_per_class: int = 6, seed: int = 4242, strength: float = 1.6, extreme: bool = True):
    """与 build_stress_images 完全同分布, 但直接返回预处理后的 (N,3,H,W) float32 与标签。"""; imgs, ys = build_stress_images(taxonomy, size, n_per_class=n_per_class, seed=seed, strength=strength, extreme=extreme)
    return np.stack([preprocess_rgb(im, size) for im in imgs]).astype(np.float32), ys

def debug_montage(taxonomy: Taxonomy, out_path: Path, n: int = 12, seed: int = 5, strength: float = 1.3) -> None:
    """可视化合成样本 (用于人工检查增强是否过于激进)。"""; rng = np.random.default_rng(seed); rz = SlotRandomizer(taxonomy, size=192); char_classes = [c for c in taxonomy.classes if c.category == "characters"]
    item_classes = [c for c in taxonomy.classes if c.category == "items"]; pool = (char_classes[: max(1, n // 2)] + item_classes[: max(1, n - n // 2)])[:n]
    cell, cols = 192, 6; canvas = np.zeros((int(math.ceil(len(pool) / cols)) * cell, cols * cell, 3), dtype=np.uint8)
    for i, cls in enumerate(pool): r, c = divmod(i, cols); canvas[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = rz.sample(cls, rng, strength=strength)
    out_path.parent.mkdir(parents=True, exist_ok=True); ok, buf = cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    if ok: buf.tofile(str(out_path))
