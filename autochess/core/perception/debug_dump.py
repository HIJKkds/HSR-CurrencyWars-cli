# -*- coding: utf-8 -*-
"""
core/perception/debug_dump.py - 感知调试导出的唯一收口实现

历史上前端调试产物曾拆成三个文件，职责同属『调试可视化导出』：
  - visualizer.py                  → 标注框/徽标/比对矩阵渲染
  - html_reporter.py               → report.html 诊断报告与控制台摘要
  - _recognizer/frame_reporter.py  → 帧编码、分段耗时会话导出与 FrameReporter 编排
现统一在本模块实现，消除重复的绘制/编码逻辑；
旧路径保留极薄转发（visualizer / html_reporter / frame_reporter），维持公开契约与调用方兼容。
"""
from __future__ import annotations

from collections import OrderedDict
import datetime
import html as html_lib
import io
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.perception.metric_engine import imread_unicode

logger = logging.getLogger("HtmlReporter")


# ---------------------------------------------------------------------------
# 一、调色板与中文绘制引擎（原 visualizer.py）
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 二、单文件 HTML 诊断报告与控制台摘要（原 html_reporter.py）
# ---------------------------------------------------------------------------

def generate_html_report(session_dir: Path, meta: Dict[str, Any]) -> None:
    """生成 report.html 交互式单文件诊断报告"""
    p = Path(session_dir)
    p.mkdir(parents=True, exist_ok=True)
    html_file = p / "report.html"

    perf = meta.get("performance", {})
    detections = meta.get("detections", [])

    esc = html_lib.escape
    rows = []
    for det in detections:
        idx = det.get("index", 0)
        cname = det.get("class_name", "")
        cn_name = det.get("cn_name", cname)
        conf = float(det.get("conf", 0.0))
        match = det.get("match") or {}
        friendly = match.get("friendly_name") or det.get("name") or "-"
        sim = float(match.get("similarity", det.get("similarity", 0.0)))

        ocr = det.get("ocr") or {}
        raw_ocr = ocr.get("raw_text") or ""
        dec = ocr.get("decision") or {}
        sem = dec.get("semantic_meaning") or ""
        adv = dec.get("action_advice") or ""

        links = [
            f'<a href="{f}" target="_blank">{title}</a>'
            for f, title in (
                (det.get("crop_file"), "切片"),
                (det.get("gallery_template_file"), "模板"),
                (det.get("comparison_card_file"), "对比卡"),
            )
            if f
        ]
        link_str = " | ".join(links) if links else "-"

        rows.append(f"""
        <tr>
          <td>{idx}</td>
          <td>{esc(str(cn_name))} ({cname})</td>
          <td>{conf:.2f}</td>
          <td>{esc(str(friendly))}</td>
          <td>{sim * 100:.1f}%</td>
          <td>{link_str}</td>
          <td>{esc(str(raw_ocr))}</td>
          <td>{esc(str(sem))}<br><small>{esc(str(adv))}</small></td>
        </tr>
        """)

    table_body = "\n".join(rows) if rows else "<tr><td colspan='8'>未检测到有效目标</td></tr>"
    total_ms = perf.get("total_pipeline_ms", 0.0)

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>视觉感知诊断报告 - {meta.get("timestamp", "")}</title>
  <style>
    body {{ font-family: sans-serif; background: #12141a; color: #e6e8ee; padding: 20px; }}
    h1 {{ color: #3b82f6; }}
    .stats {{ margin-bottom: 20px; color: #8892a4; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
    th, td {{ border: 1px solid #2c3240; padding: 8px 12px; text-align: left; }}
    th {{ background: #1a1d26; color: #06b6d4; }}
    tr:nth-child(even) {{ background: #161822; }}
    a {{ color: #3b82f6; text-decoration: none; }}
  </style>
</head>
<body>
  <h1>视觉感知全要素诊断报告</h1>
  <div class="stats">
    时间: {meta.get("datetime", "")} | 来源: {meta.get("source", "")} | 总耗时: {total_ms:.1f}ms
  </div>
  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>类别</th>
        <th>置信度</th>
        <th>匹配名称</th>
        <th>相似度</th>
        <th>产物链接</th>
        <th>OCR 原文</th>
        <th>语义与动作</th>
      </tr>
    </thead>
    <tbody>
      {table_body}
    </tbody>
  </table>
</body>
</html>
"""
    html_file.write_text(html_content, encoding="utf-8")


def print_terminal_summary(meta: Dict[str, Any]) -> None:
    """在控制台打印简短 ASCII 摘要"""
    perf = meta.get("performance", {})
    detections = meta.get("detections", [])
    print("=" * 60)
    print(f"感知报告摘要 | 来源: {meta.get('source', '')} | 目标数: {len(detections)}")
    for d in detections:
        match_info = d.get("match") or {}
        name = d.get("name") or match_info.get("friendly_name") or d.get("class_name")
        conf = float(d.get("conf", 0.0))
        sim = float(d.get("similarity", match_info.get("similarity", 0.0)))
        print(f" - [{d.get('class_name')}] {name} (conf={conf:.2f}, sim={sim:.2f})")
    print(f"标注图路径: {meta.get('annotated_path', '')}")
    print(f"总流水线耗时: {perf.get('total_pipeline_ms', 0.0):.1f}ms")
    print("=" * 60)


# ---------------------------------------------------------------------------
# 三、帧编码、会话导出与 FrameReporter 编排（原 _recognizer/frame_reporter.py）
# ---------------------------------------------------------------------------

def encode_frame_to_bytes_io(frame: np.ndarray, ext: str = ".jpg") -> io.BytesIO:
    """将 OpenCV ndarray 图像在纯内存中编码为 io.BytesIO 缓冲区（不触及磁盘）。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("frame must be a non-empty numpy.ndarray")
    norm_ext = str(ext or ".jpg").strip()
    if not norm_ext.startswith("."):
        norm_ext = f".{norm_ext}"
    ok, encoded = cv2.imencode(norm_ext, frame)
    if not ok or encoded is None:
        raise RuntimeError(f"cv2.imencode failed for extension '{norm_ext}'")
    buf = io.BytesIO(encoded.tobytes())
    buf.seek(0)
    return buf


class FrameReporter:
    """帧渲染、分段耗时统计与离线会话导出器"""

    @staticmethod
    def draw_detections(
        owner: Any,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> np.ndarray:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame
        vis = frame.copy()
        drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
        for det in detections:
            box = det.get("box", [0, 0, 0, 0])
            cid = int(det.get("class_id", 0))
            color = COLOR_PALETTE.get(cid, (0, 255, 0))
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            name = det.get("name") or det.get("cn_name") or det.get("class_name", "")
            conf = float(det.get("conf", 0.0))
            sim = float(det.get("similarity", 0.0))
            label = f"{name} ({conf:.2f}|{sim:.2f})" if sim > 0 else f"{name} {conf:.2f}"
            vis = drawer.draw_banner_text(vis, label, (x1, max(0, y1 - 18)), font_size=14)
        return vis

    @staticmethod
    def render_full_annotations(
        owner: Any,
        frame: np.ndarray,
        targets: List[Dict[str, Any]],
        capture_ms: float = 0.0,
        yolo_ms: float = 0.0,
        metric_ms: float = 0.0,
        ocr_ms: float = 0.0,
    ) -> np.ndarray:
        drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
        return render_full_annotations(
            drawer,
            frame,
            targets,
            capture_ms,
            yolo_ms,
            metric_ms,
            ocr_ms,
            device_str=getattr(owner, "device", "cpu"),
        )

    @classmethod
    def process_and_identify(
        cls,
        owner: Any,
        frame: Optional[np.ndarray],
        source_name: str = "capture",
        capture_ms: float = 0.0,
        fast_mode: bool = False,
        save_session: Optional[bool] = None,
        write_preview_file: Optional[bool] = None,
        render_annotations: bool = True,
    ) -> Optional[Dict[str, Any]]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            return None

        t0 = time.perf_counter()
        raw_result = owner.recognize(frame)
        pipeline_ms = (time.perf_counter() - t0) * 1000.0

        extra_info = raw_result.get("extra_info", {}) or {}
        timing_raw = raw_result.get("timing_ms") or extra_info.get("timing_ms") or {}
        if isinstance(timing_raw, dict) and timing_raw:
            yolo_ms = float(timing_raw.get("yolo_ms", pipeline_ms) or 0.0)
            metric_ms = float(timing_raw.get("metric_ms", 0.0) or 0.0)
            ocr_ms = float(timing_raw.get("ocr_ms", 0.0) or 0.0)
        else:
            yolo_ms = pipeline_ms
            metric_ms = 0.0
            ocr_ms = 0.0

        detections = raw_result.get("detections", [])
        w, h = raw_result.get("resolution", (frame.shape[1], frame.shape[0]))
        targets = [{**det, "index": i} for i, det in enumerate(detections, 1)]

        should_save = getattr(owner, "save_session_default", False) if save_session is None else bool(save_session)
        should_write_preview = (
            bool(getattr(owner, "write_preview_default", True))
            if write_preview_file is None
            else bool(write_preview_file)
        )

        if not render_annotations and not should_save and not should_write_preview:
            annotated_frame = frame
        else:
            render_fn = getattr(owner, "_render_full_annotations", None)
            annotated_frame = (
                render_fn(frame, targets, capture_ms, yolo_ms, metric_ms, ocr_ms)
                if callable(render_fn)
                else cls.draw_detections(owner, frame, targets)
            )

        now = datetime.datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")

        report: Dict[str, Any] = {
            "source": source_name,
            "timestamp": timestamp,
            "datetime": now.isoformat(),
            "resolution": {"width": w, "height": h},
            "performance": {
                "capture_ms": capture_ms,
                "yolo_infer_ms": round(yolo_ms, 3),
                "deep_metric_ms": round(metric_ms, 3),
                "ocr_infer_ms": round(ocr_ms, 3),
                "total_pipeline_ms": round(pipeline_ms + capture_ms, 3),
            },
            "timing_ms": {
                "yolo_ms": round(yolo_ms, 3),
                "metric_ms": round(metric_ms, 3),
                "ocr_ms": round(ocr_ms, 3),
            },
            "detections": targets,
            "ocr_results": raw_result.get("ocr_results", []),
            "extra_info": extra_info,
            "raw_frame": frame,
            "annotated_frame": annotated_frame,
            "session_dir": "",
            "report_path": "",
            "annotated_path": "",
        }

        if should_save:
            session_dir = owner.output_base / "sessions" / f"session_{timestamp}"
            for sub in ("crops", "matched_gallery", "comparisons"):
                (session_dir / sub).mkdir(parents=True, exist_ok=True)

            ann_path = session_dir / "annotated_capture.png"
            cv2.imencode(".png", frame)[1].tofile(str(session_dir / "raw_capture.png"))
            cv2.imencode(".png", annotated_frame)[1].tofile(str(ann_path))

            drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
            records: List[Dict[str, Any]] = []

            for t in targets:
                idx = t["index"]
                x1, y1, x2, y2 = t["box"]
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_rel = f"crops/{idx:02d}_{t['class_name']}.png"
                    cv2.imencode(".png", crop)[1].tofile(str(session_dir / crop_rel))
                    t["crop_file"] = crop_rel

                    m_info = t.get("match") or {}
                    tmpl_p = m_info.get("template_path", "") if isinstance(m_info, dict) else ""
                    gal_img = imread_unicode(tmpl_p) if tmpl_p and Path(tmpl_p).exists() else None
                    if gal_img is None or gal_img.size == 0:
                        gal_img = np.full_like(crop, 128)

                    gal_rel = f"matched_gallery/{idx:02d}_gallery.png"
                    cv2.imencode(".png", gal_img)[1].tofile(str(session_dir / gal_rel))
                    t["gallery_template_file"] = gal_rel

                    comp_rel = f"comparisons/{idx:02d}_comparison.png"
                    build_pair_comparison_card(
                        drawer,
                        crop,
                        gal_img,
                        t.get("name") or t.get("cn_name") or "",
                        t.get("name") or "-",
                        float(t.get("similarity", 0.0)),
                        float(t.get("conf", 0.0)),
                        session_dir / comp_rel,
                    )
                    t["comparison_card_file"] = comp_rel

                    records.append({
                        "index": idx,
                        "cn_name": t.get("cn_name", ""),
                        "crop_img": crop,
                        "gallery_img": gal_img,
                        "friendly_name": t.get("name") or "-",
                        "similarity": float(t.get("similarity", 0.0)),
                        "yolo_conf": float(t.get("conf", 0.0)),
                        "box": t.get("box", [0, 0, 0, 0]),
                    })

            build_overview_comparison_board(drawer, records, session_dir / "overview_comparison_board.png")
            generate_html_report(session_dir, report)

            report["session_dir"] = str(session_dir)
            report["report_path"] = str(session_dir / "report.html")
            report["annotated_path"] = str(ann_path)
        else:
            if should_write_preview:
                preview_path = owner.output_base / "live_preview.jpg"
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".jpg", annotated_frame)[1].tofile(str(preview_path))
                report["annotated_path"] = str(preview_path)

        return report


__all__ = [
    "COLOR_PALETTE",
    "ChineseLabelDrawer",
    "put_chinese_text",
    "get_default_label_drawer",
    "fit_to_square",
    "render_full_annotations",
    "build_pair_comparison_card",
    "build_overview_comparison_board",
    "generate_html_report",
    "print_terminal_summary",
    "encode_frame_to_bytes_io",
    "FrameReporter",
]
