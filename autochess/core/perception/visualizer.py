# -*- coding: utf-8 -*-
"""
core/perception/visualizer.py - 视觉识别标注绘制器与比对矩阵渲染引擎
从 core/recognizer.py 抽离，实现『推理管线』与『可视化渲染』正交解耦。
"""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 类别视觉调色板 (BGR 格式)
COLOR_PALETTE: Dict[int, Tuple[int, int, int]] = {
    0: (0, 70, 240),     # 战斗按钮: 鲜红
    1: (220, 200, 0),    # 刷新按钮: 青蓝
    2: (200, 50, 180),   # 经验按钮: 紫红
    3: (0, 215, 255),    # 金币: 金黄
    4: (235, 160, 50),   # 人口: 天蓝
    5: (50, 205, 50),    # 上场卡槽: 翠绿
    6: (255, 144, 30),   # 备战席: 靓蓝
    7: (140, 120, 245),  # 商店卡牌: 珊瑚红/粉红
    8: (180, 105, 255),  # 装备物品: 梦幻紫
    9: (0, 255, 127),    # 掉落矿物: 春绿
    10: (80, 90, 255),   # 生命值数值栏: 朱红
    11: (255, 220, 100), # 阶段数数值栏: 浅青
    12: (50, 190, 255),  # 奇遇伙伴栏: 琥珀橙
    13: (100, 220, 160), # 自动战斗检测栏: 浅绿
    14: (255, 100, 220), # 特殊商店栏: 品红
}

_OCR_SEMANTIC_COLORS: Dict[str, Tuple[int, int, int]] = {
    "num_gold": (0, 140, 180),
    "btn_buy_exp": (140, 40, 120),
    "num_pop": (160, 100, 20),
    "btn_refresh": (120, 100, 0),
    "num_hp": (60, 60, 180),
    "num_stage": (160, 140, 40),
    "slot_partner": (30, 120, 180),
    "slot_special_shop": (170, 60, 150),
}

_TEXT_PATCH_CACHE_MAX_SIZE: int = 2048
_TEXT_PATCH_CACHE_LOCK = threading.RLock()
_TEXT_PATCH_CACHE: "OrderedDict[Tuple[str, int, Tuple[int, int, int], Tuple[int, int, int]], np.ndarray]" = OrderedDict()
_DEFAULT_LABEL_DRAWER: Optional[ChineseLabelDrawer] = None


def get_default_label_drawer() -> ChineseLabelDrawer:
    global _DEFAULT_LABEL_DRAWER
    with _TEXT_PATCH_CACHE_LOCK:
        if _DEFAULT_LABEL_DRAWER is None:
            _DEFAULT_LABEL_DRAWER = ChineseLabelDrawer()
        return _DEFAULT_LABEL_DRAWER


def put_chinese_text(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_size: int = 18,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Optional[Tuple[int, int, int]] = (0, 0, 0),
    padding: int = 4,
    drawer: Optional[ChineseLabelDrawer] = None,
) -> np.ndarray:
    """
    在 OpenCV BGR 图像上绘制中文文本。
    当 bg_color is not None 时，利用模块级贴图缓存直接贴图加速，避免每帧重复 PIL 转换。
    """
    if not text or img is None or img.size == 0:
        return img

    d = drawer or get_default_label_drawer()
    x, y = pos
    ih, iw = img.shape[:2]

    if bg_color is not None:
        tc_tuple = tuple(int(c) for c in text_color)
        bg_tuple = tuple(int(c) for c in bg_color)
        cache_key = (str(text), int(font_size), tc_tuple, bg_tuple)

        with _TEXT_PATCH_CACHE_LOCK:
            patch = _TEXT_PATCH_CACHE.get(cache_key)
            if patch is not None:
                _TEXT_PATCH_CACHE.move_to_end(cache_key)

        if patch is None:
            font = d.get_font(font_size)
            tw, th = d.get_text_size(text, font_size)
            patch_w = max(1, tw + padding * 2)
            patch_h = max(1, th + padding * 2)
            patch = np.full((patch_h, patch_w, 3), bg_tuple, dtype=np.uint8)
            patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
            pil_patch = Image.fromarray(patch_rgb)
            ImageDraw.Draw(pil_patch).text((padding, padding), text, font=font, fill=(tc_tuple[2], tc_tuple[1], tc_tuple[0]))
            patch = cv2.cvtColor(np.asarray(pil_patch), cv2.COLOR_RGB2BGR)

            with _TEXT_PATCH_CACHE_LOCK:
                _TEXT_PATCH_CACHE[cache_key] = patch
                _TEXT_PATCH_CACHE.move_to_end(cache_key)
                while len(_TEXT_PATCH_CACHE) > _TEXT_PATCH_CACHE_MAX_SIZE:
                    _TEXT_PATCH_CACHE.popitem(last=False)

        ph, pw = patch.shape[:2]
        bg_x1 = x - padding
        bg_y1 = y - padding
        bg_x2 = bg_x1 + pw
        bg_y2 = bg_y1 + ph

        # 边界裁剪直接拷贝贴图
        x1_clip = max(0, bg_x1)
        y1_clip = max(0, bg_y1)
        x2_clip = min(iw, bg_x2)
        y2_clip = min(ih, bg_y2)

        if x2_clip > x1_clip and y2_clip > y1_clip:
            px1 = x1_clip - bg_x1
            py1 = y1_clip - bg_y1
            px2 = px1 + (x2_clip - x1_clip)
            py2 = py1 + (y2_clip - y1_clip)
            img[y1_clip:y2_clip, x1_clip:x2_clip] = patch[py1:py2, px1:px2]
        return img
    else:
        # 无背景色，直接按 ROI 绘制透明文字
        font = d.get_font(font_size)
        try:
            bbox = font.getbbox(text)
            l, t, r, b = bbox
        except Exception:
            tw, th = d.get_text_size(text, font_size)
            l, t, r, b = 0, 0, tw, th

        pad = 2
        x1 = max(0, x + l - pad)
        y1 = max(0, y + t - pad)
        x2 = min(iw, x + r + pad)
        y2 = min(ih, y + b + pad)
        if x2 > x1 and y2 > y1:
            roi_rgb = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(roi_rgb)
            tc = text_color
            ImageDraw.Draw(pil_img).text((x - x1, y - y1), text, font=font, fill=(tc[2], tc[1], tc[0]))
            img[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        return img


class ChineseLabelDrawer:
    """
    负责在 OpenCV BGR 图像上高质量渲染抗锯齿中文字体与多功能信息徽标。
    1. 字体句柄缓存，避免重复加载 TTF；
    2. 支持 draw_banner_texts_batch 批量一次性渲染，消除逐框 round-trip 内存风暴；
    3. 支持 put_chinese_text 贴图缓存直接贴图。
    """

    def __init__(self) -> None:
        font_candidates = [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
        self.font_path: Optional[str] = next((p for p in font_candidates if os.path.exists(p)), None)
        self._font_cache: Dict[int, Any] = {}

    def get_font(self, size: int) -> Any:
        if size not in self._font_cache:
            font = None
            if self.font_path:
                try:
                    font = ImageFont.truetype(self.font_path, size)
                except Exception:
                    pass
            self._font_cache[size] = font or ImageFont.load_default()
        return self._font_cache[size]

    def get_text_size(self, text: str, font_size: int = 18) -> Tuple[int, int]:
        font = self.get_font(font_size)
        try:
            bbox = font.getbbox(text)
            return bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            return len(text) * font_size // 2, font_size

    def draw_banner_texts_batch(
        self,
        bgr_img: np.ndarray,
        items: List[Dict[str, Any]],
    ) -> np.ndarray:
        if not items:
            return bgr_img

        ih, iw = bgr_img.shape[:2]

        # ① 背景块：与原先逐项 addWeighted 完全一致（只动小矩形）
        for it in items:
            alpha = it.get("alpha", 0.82)
            text = it.get("text", "")
            if alpha <= 0.0 or not text:
                continue
            x, y = it.get("pos", (0, 0))
            tw, th = self.get_text_size(text, it.get("font_size", 18))
            pad = it.get("padding", 4)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(iw, x + tw + pad * 2), min(ih, y + th + pad * 2)
            if x2 > x1 and y2 > y1:
                overlay = bgr_img[y1:y2, x1:x2].copy()
                bg_rect = np.full_like(overlay, it.get("bg_color", (0, 0, 0)), dtype=np.uint8)
                cv2.addWeighted(bg_rect, alpha, overlay, 1.0 - alpha, 0, overlay)
                bgr_img[y1:y2, x1:x2] = overlay

        # ② 文字：按"字形实际影响区域"取 ROI 做 PIL 往返后写回（不再整帧转换）
        for it in items:
            text = it.get("text", "")
            if not text:
                continue
            x, y = it.get("pos", (0, 0))
            font = self.get_font(it.get("font_size", 18))
            l, t, r, b = font.getbbox(text)                     # 字形外框（相对绘制原点）
            pad = 2
            x1 = max(0, x + l - pad); y1 = max(0, y + t - pad)
            x2 = min(iw, x + r + pad); y2 = min(ih, y + b + pad)
            if x2 <= x1 or y2 <= y1:
                continue
            roi_rgb = cv2.cvtColor(bgr_img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(roi_rgb)
            tc = it.get("text_color", (255, 255, 255))
            ImageDraw.Draw(pil_img).text((x - x1, y - y1), text, font=font, fill=(tc[2], tc[1], tc[0]))
            bgr_img[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        return bgr_img

    def draw_banner_text(
        self,
        bgr_img: np.ndarray,
        text: str,
        pos: Tuple[int, int],
        font_size: int = 18,
        bg_color: Tuple[int, int, int] = (0, 0, 0),
        text_color: Tuple[int, int, int] = (255, 255, 255),
        alpha: float = 0.82,
        padding: int = 4,
    ) -> np.ndarray:
        return self.draw_banner_texts_batch(
            bgr_img,
            [
                {
                    "text": text,
                    "pos": pos,
                    "font_size": font_size,
                    "bg_color": bg_color,
                    "text_color": text_color,
                    "alpha": alpha,
                    "padding": padding,
                }
            ],
        )

    def put_chinese_text(
        self,
        bgr_img: np.ndarray,
        text: str,
        pos: Tuple[int, int],
        font_size: int = 18,
        text_color: Tuple[int, int, int] = (255, 255, 255),
        bg_color: Optional[Tuple[int, int, int]] = (0, 0, 0),
        padding: int = 4,
    ) -> np.ndarray:
        return put_chinese_text(
            img=bgr_img,
            text=text,
            pos=pos,
            font_size=font_size,
            text_color=text_color,
            bg_color=bg_color,
            padding=padding,
            drawer=self,
        )


def fit_to_square(img: np.ndarray, size: int) -> np.ndarray:
    """等比例缩放并居中贴入 size x size 纯色黑底中"""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    scale = min(size / w, size / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((size, size, 3), 20, dtype=np.uint8)
    y_start = (size - nh) // 2
    x_start = (size - nw) // 2
    canvas[y_start : y_start + nh, x_start : x_start + nw] = resized
    return canvas


def render_full_annotations(
    font_drawer: ChineseLabelDrawer,
    frame: np.ndarray,
    targets: List[Dict[str, Any]],
    cap_ms: float,
    yolo_ms: float,
    metric_ms: float,
    ocr_ms: float = 0.0,
    device_str: str = "cpu",
) -> np.ndarray:
    """在画面上绘制高精细标注框与中文徽章（批量单次 PIL 转换）"""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    banner_h = 42
    hud_overlay = annotated[0:banner_h, 0:w].copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, banner_h), (25, 25, 30), -1)
    cv2.addWeighted(hud_overlay, 0.85, annotated[0:banner_h, 0:w], 0.15, 0, annotated[0:banner_h, 0:w])

    hud_text = (
        f"srcw截图器 | 目标检出: {len(targets)} | "
        f"耗时: 截屏 {cap_ms:.1f}ms + YOLO {yolo_ms:.1f}ms + 度量 {metric_ms:.1f}ms + OCR {ocr_ms:.1f}ms | 硬件: {device_str}"
    )
    text_items: List[Dict[str, Any]] = [
        {
            "text": hud_text,
            "pos": (18, 9),
            "font_size": 16,
            "bg_color": (35, 35, 45),
            "text_color": (0, 240, 255),
            "alpha": 0.0,
            "padding": 4,
        }
    ]

    for t in targets:
        cid = t["class_id"]
        x1, y1, x2, y2 = t["box"]
        color = COLOR_PALETTE.get(cid, (200, 200, 200))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        cx, cy = int(round(float(t["center"][0]))), int(round(float(t["center"][1])))
        cv2.drawMarker(annotated, (cx, cy), color, cv2.MARKER_CROSS, 10, 2)

        idx_str = f"#{t['index']:02d}"
        cls_str = t["cn_name"]
        conf_str = f"{int(t['conf'] * 100)}%"

        if t.get("ocr") and t["ocr"].get("raw_text"):
            ocr_d = t["ocr"]["decision"]
            raw_t = t["ocr"]["raw_text"]
            cls_k = t["class_name"]

            if cls_k in _OCR_SEMANTIC_COLORS:
                badge_text = f"{idx_str} [{cls_str}] OCR:{ocr_d['semantic_meaning']}"
                bg_c = _OCR_SEMANTIC_COLORS[cls_k]
            elif cls_k == "btn_battle":
                sugg = ocr_d.get("suggested_state") or "State 0"
                badge_text = f"{idx_str} [{cls_str}] OCR:'{raw_t}' ➜ {sugg}"
                bg_c = (20, 70, 190)
            elif cls_k == "slot_shop":
                strat = (ocr_d.get("matched_strategy") or ocr_d.get("matched_environment")) if ocr_d else None
                if strat:
                    badge_text = f"{idx_str} [{cls_str}] 【{strat['title']}】 {strat['tier']}|权重:{strat['weight']}"
                elif t.get("match") and t["match"].get("similarity", 0) >= 0.70:
                    m = t["match"]
                    badge_text = f"{idx_str} [{cls_str}] {m['friendly_name']}({int(m['similarity']*100)}%) | OCR:'{raw_t[:12]}'"
                else:
                    badge_text = f"{idx_str} [{cls_str}] {ocr_d['semantic_meaning'][:28]}"
                bg_c = (90, 40, 120)
            else:
                badge_text = f"{idx_str} [{cls_str}] OCR:'{raw_t}' | 置信:{conf_str}"
                bg_c = (40, 40, 40)
        elif t.get("match"):
            m = t["match"]
            sim_str = f"{int(m['similarity'] * 100)}%"
            badge_text = f"{idx_str} [{cls_str}] {m['friendly_name']} | 相似度:{sim_str} | 置信:{conf_str}"
            bg_c = (20, 30, 70) if m.get("category") == "characters" else (60, 20, 70)
        else:
            badge_text = f"{idx_str} [{cls_str}] 置信度:{conf_str}"
            bg_c = (30, 30, 30)

        tag_y = max(banner_h + 2, y1 - 24)
        text_items.append(
            {
                "text": badge_text,
                "pos": (x1, tag_y),
                "font_size": 14,
                "bg_color": bg_c,
                "text_color": (255, 255, 255),
                "alpha": 0.85,
                "padding": 4,
            }
        )

    return font_drawer.draw_banner_texts_batch(annotated, text_items)


def build_pair_comparison_card(
    font_drawer: ChineseLabelDrawer,
    crop_img: np.ndarray,
    gallery_img: np.ndarray,
    target_title: str,
    match_title: str,
    similarity: float,
    yolo_conf: float,
    save_path: Path,
) -> None:
    box_size = 180
    c_thumb = fit_to_square(crop_img, box_size)
    g_thumb = fit_to_square(gallery_img, box_size)

    card_w, card_h = 440, 270
    card = np.full((card_h, card_w, 3), 32, dtype=np.uint8)

    card = font_drawer.draw_banner_text(card, f"{target_title} <=> {match_title}", (16, 12), font_size=15, text_color=(0, 240, 255), alpha=0.0)
    card = font_drawer.draw_banner_text(card, f"相似度: {similarity*100:.1f}% | 置信度: {yolo_conf*100:.1f}%", (16, 38), font_size=13, text_color=(200, 220, 200), alpha=0.0)

    y_off, x1_off, x2_off = 68, 24, 236
    card[y_off : y_off + box_size, x1_off : x1_off + box_size] = c_thumb
    card[y_off : y_off + box_size, x2_off : x2_off + box_size] = g_thumb

    cv2.rectangle(card, (x1_off, y_off), (x1_off + box_size, y_off + box_size), (80, 80, 80), 1)
    cv2.rectangle(card, (x2_off, y_off), (x2_off + box_size, y_off + box_size), (0, 200, 100), 2)
    cv2.putText(card, "<=>", (204, y_off + box_size // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)

    card = font_drawer.draw_banner_text(card, "【截获切片】", (x1_off + 45, y_off + box_size + 4), font_size=12, text_color=(180, 180, 180), alpha=0.0)
    card = font_drawer.draw_banner_text(card, "【图库参考模板】", (x2_off + 35, y_off + box_size + 4), font_size=12, text_color=(0, 240, 120), alpha=0.0)

    cv2.imencode(".png", card)[1].tofile(str(save_path))


def build_overview_comparison_board(
    font_drawer: ChineseLabelDrawer,
    records: List[Dict[str, Any]],
    save_path: Path,
) -> None:
    if not records:
        blank = np.full((120, 500, 3), 35, dtype=np.uint8)
        blank = font_drawer.draw_banner_text(blank, "本帧未检出需要匹配的卡槽或装备目标", (30, 45), font_size=16, text_color=(200, 200, 200), alpha=0.0)
        cv2.imencode(".png", blank)[1].tofile(str(save_path))
        return

    row_h, board_w, header_h, thumb_size = 100, 920, 60, 76
    board_h = header_h + len(records) * row_h + 20
    board = np.full((board_h, board_w, 3), 28, dtype=np.uint8)
    cv2.line(board, (20, header_h - 5), (board_w - 20, header_h - 5), (60, 60, 70), 1)

    text_items: List[Dict[str, Any]] = [
        {
            "text": f"星穹铁道视觉识别全要素比对矩阵总览 (共成功匹配 {len(records)} 个目标)",
            "pos": (20, 18),
            "font_size": 18,
            "text_color": (0, 240, 255),
            "alpha": 0.0,
        }
    ]

    for i, r in enumerate(records):
        y_base = header_h + i * row_h
        if i % 2 == 1:
            board[y_base : y_base + row_h - 6, 15 : board_w - 15] = (36, 36, 42)

        c_thumb = fit_to_square(r["crop_img"], thumb_size)
        g_thumb = fit_to_square(r["gallery_img"], thumb_size)
        board[y_base + 8 : y_base + 8 + thumb_size, 170 : 170 + thumb_size] = c_thumb
        board[y_base + 8 : y_base + 8 + thumb_size, 280 : 280 + thumb_size] = g_thumb

        cv2.rectangle(board, (170, y_base + 8), (170 + thumb_size, y_base + 8 + thumb_size), (80, 80, 80), 1)
        cv2.rectangle(board, (280, y_base + 8), (280 + thumb_size, y_base + 8 + thumb_size), (0, 220, 120), 2)
        cv2.putText(board, "=>", (252, y_base + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)

        sim_val = r["similarity"]
        sim_color = (50, 240, 100) if sim_val >= 0.7 else ((50, 200, 255) if sim_val >= 0.5 else (100, 100, 255))

        text_items.extend([
            {
                "text": f"#{r['index']:02d} {r['cn_name']}",
                "pos": (24, y_base + 32),
                "font_size": 15,
                "text_color": (220, 220, 220),
                "alpha": 0.0,
            },
            {
                "text": f"匹配模板: {r['friendly_name']}",
                "pos": (380, y_base + 18),
                "font_size": 16,
                "text_color": (0, 255, 180),
                "alpha": 0.0,
            },
            {
                "text": f"度量相似度: {sim_val*100:.1f}%  |  YOLO置信度: {r['yolo_conf']*100:.1f}%  |  坐标: {r['box']}",
                "pos": (380, y_base + 48),
                "font_size": 13,
                "text_color": sim_color,
                "alpha": 0.0,
            },
        ])

    board = font_drawer.draw_banner_texts_batch(board, text_items)
    cv2.imencode(".png", board)[1].tofile(str(save_path))
