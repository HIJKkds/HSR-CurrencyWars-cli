# -*- coding: utf-8 -*-
"""core/perception/debug_dump.py - 感知调试导出的唯一收口实现。

原 visualizer.py（标注渲染）/ html_reporter.py（report.html 与控制台摘要）/
_recognizer/frame_reporter.py（帧编码、分段耗时会话导出与 FrameReporter 编排）已统一收口于此。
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

# 类别视觉调色板 (BGR 格式)
COLOR_PALETTE: Dict[int, Tuple[int, int, int]] = {
    0: (0, 70, 240), 1: (220, 200, 0), 2: (200, 50, 180), 3: (0, 215, 255), 4: (235, 160, 50),
    5: (50, 205, 50), 6: (255, 144, 30), 7: (140, 120, 245), 8: (180, 105, 255), 9: (0, 255, 127),
    10: (80, 90, 255), 11: (255, 220, 100), 12: (50, 190, 255), 13: (100, 220, 160), 14: (255, 100, 220),
}
_OCR_SEMANTIC_COLORS: Dict[str, Tuple[int, int, int]] = {
    "num_gold": (0, 140, 180), "btn_buy_exp": (140, 40, 120), "num_pop": (160, 100, 20),
    "btn_refresh": (120, 100, 0), "num_hp": (60, 60, 180), "num_stage": (160, 140, 40),
    "slot_partner": (30, 120, 180), "slot_special_shop": (170, 60, 150),
}

_TEXT_PATCH_CACHE_MAX_SIZE = 2048
_TEXT_PATCH_CACHE_LOCK = threading.RLock()
_TEXT_PATCH_CACHE: "OrderedDict[Tuple[str, int, Tuple[int, int, int], Tuple[int, int, int]], np.ndarray]" = OrderedDict()
_DEFAULT_LABEL_DRAWER: Optional["ChineseLabelDrawer"] = None


def get_default_label_drawer() -> "ChineseLabelDrawer":
    global _DEFAULT_LABEL_DRAWER
    with _TEXT_PATCH_CACHE_LOCK:
        if _DEFAULT_LABEL_DRAWER is None:
            _DEFAULT_LABEL_DRAWER = ChineseLabelDrawer()
        return _DEFAULT_LABEL_DRAWER


def _build_text_patch(drawer, text: str, font_size: int, text_color, bg_color, padding: int) -> np.ndarray:
    """渲染并缓存「文字 + 背景色块」贴图，避免每帧重复 PIL 往返。"""
    cache_key = (str(text), int(font_size), tuple(text_color), tuple(bg_color))
    with _TEXT_PATCH_CACHE_LOCK:
        patch = _TEXT_PATCH_CACHE.get(cache_key)
        if patch is not None:
            _TEXT_PATCH_CACHE.move_to_end(cache_key)
            return patch
    tw, th = drawer.get_text_size(text, font_size)
    patch = np.full((max(1, th + padding * 2), max(1, tw + padding * 2), 3), bg_color, dtype=np.uint8)
    pil_patch = Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
    tc = tuple(text_color)
    ImageDraw.Draw(pil_patch).text((padding, padding), text, font=drawer.get_font(font_size), fill=(tc[2], tc[1], tc[0]))
    patch = cv2.cvtColor(np.asarray(pil_patch), cv2.COLOR_RGB2BGR)
    with _TEXT_PATCH_CACHE_LOCK:
        _TEXT_PATCH_CACHE[cache_key] = patch
        _TEXT_PATCH_CACHE.move_to_end(cache_key)
        while len(_TEXT_PATCH_CACHE) > _TEXT_PATCH_CACHE_MAX_SIZE:
            _TEXT_PATCH_CACHE.popitem(last=False)
    return patch


def put_chinese_text(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_size: int = 18,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Optional[Tuple[int, int, int]] = (0, 0, 0),
    padding: int = 4,
    drawer: Optional["ChineseLabelDrawer"] = None,
) -> np.ndarray:
    """在 OpenCV BGR 图像上绘制中文文本（有底色时走模块级贴图缓存直接贴图）。"""
    if not text or img is None or img.size == 0:
        return img
    d = drawer or get_default_label_drawer()
    x, y = pos
    ih, iw = img.shape[:2]
    if bg_color is not None:
        patch = _build_text_patch(d, text, font_size, [int(c) for c in text_color], [int(c) for c in bg_color], padding)
        ph, pw = patch.shape[:2]
        bx, by = x - padding, y - padding
        x1, y1, x2, y2 = max(0, bx), max(0, by), min(iw, bx + pw), min(ih, by + ph)
        if x2 > x1 and y2 > y1:
            img[y1:y2, x1:x2] = patch[y1 - by:y2 - by, x1 - bx:x2 - bx]
        return img
    font = d.get_font(font_size)  # 无背景色，直接按 ROI 绘制透明文字
    try:
        l, t, r, b = font.getbbox(text)
    except Exception:
        tw, th = d.get_text_size(text, font_size)
        l, t, r, b = 0, 0, tw, th
    x1, y1, x2, y2 = max(0, x + l - 2), max(0, y + t - 2), min(iw, x + r + 2), min(ih, y + b + 2)
    if x2 > x1 and y2 > y1:
        pil_img = Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        tc = text_color
        ImageDraw.Draw(pil_img).text((x - x1, y - y1), text, font=font, fill=(tc[2], tc[1], tc[0]))
        img[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    return img


class ChineseLabelDrawer:
    """在 OpenCV BGR 图像上高质量渲染抗锯齿中文字体与多功能信息徽标。"""

    def __init__(self) -> None:
        self.font_path: Optional[str] = next(
            (p for p in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc",
                         r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf")
             if os.path.exists(p)), None)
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
        try:
            bbox = self.get_font(font_size).getbbox(text)
            return bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            return len(text) * font_size // 2, font_size

    def draw_banner_texts_batch(self, bgr_img: np.ndarray, items: List[Dict[str, Any]]) -> np.ndarray:
        if not items:
            return bgr_img
        ih, iw = bgr_img.shape[:2]
        for it in items:  # ① 背景块：与原先逐项 addWeighted 完全一致（只动小矩形）
            alpha = it.get("alpha", 0.82)
            text = it.get("text", "")
            if alpha <= 0.0 or not text:
                continue
            x, y = it.get("pos", (0, 0))
            tw, th = self.get_text_size(text, it.get("font_size", 18))
            pad = it.get("padding", 4)
            x1, y1, x2, y2 = max(0, x - pad), max(0, y - pad), min(iw, x + tw + pad * 2), min(ih, y + th + pad * 2)
            if x2 > x1 and y2 > y1:
                overlay = bgr_img[y1:y2, x1:x2].copy()
                bg_rect = np.full_like(overlay, it.get("bg_color", (0, 0, 0)), dtype=np.uint8)
                cv2.addWeighted(bg_rect, alpha, overlay, 1.0 - alpha, 0, overlay)
                bgr_img[y1:y2, x1:x2] = overlay
        for it in items:  # ② 文字：按字形实际影响区域取 ROI 做 PIL 往返后写回（不再整帧转换）
            text = it.get("text", "")
            if not text:
                continue
            x, y = it.get("pos", (0, 0))
            font = self.get_font(it.get("font_size", 18))
            l, t, r, b = font.getbbox(text)
            x1, y1, x2, y2 = max(0, x + l - 2), max(0, y + t - 2), min(iw, x + r + 2), min(ih, y + b + 2)
            if x2 <= x1 or y2 <= y1:
                continue
            pil_img = Image.fromarray(cv2.cvtColor(bgr_img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            tc = it.get("text_color", (255, 255, 255))
            ImageDraw.Draw(pil_img).text((x - x1, y - y1), text, font=font, fill=(tc[2], tc[1], tc[0]))
            bgr_img[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        return bgr_img

    def draw_banner_text(
        self, bgr_img: np.ndarray, text: str, pos: Tuple[int, int], font_size: int = 18,
        bg_color: Tuple[int, int, int] = (0, 0, 0), text_color: Tuple[int, int, int] = (255, 255, 255),
        alpha: float = 0.82, padding: int = 4,
    ) -> np.ndarray:
        return self.draw_banner_texts_batch(bgr_img, [{
            "text": text, "pos": pos, "font_size": font_size, "bg_color": bg_color,
            "text_color": text_color, "alpha": alpha, "padding": padding,
        }])

    def put_chinese_text(self, bgr_img: np.ndarray, text: str, pos: Tuple[int, int], font_size: int = 18,
                         text_color: Tuple[int, int, int] = (255, 255, 255),
                         bg_color: Optional[Tuple[int, int, int]] = (0, 0, 0), padding: int = 4) -> np.ndarray:
        return put_chinese_text(
            img=bgr_img, text=text, pos=pos, font_size=font_size,
            text_color=text_color, bg_color=bg_color, padding=padding, drawer=self,
        )


def fit_to_square(img: np.ndarray, size: int) -> np.ndarray:
    """等比例缩放并居中贴入 size x size 纯色黑底中"""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    scale = min(size / w, size / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    canvas = np.full((size, size, 3), 20, dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def _badge_style(t: Dict[str, Any], idx_str: str, cls_str: str, conf_str: str) -> Tuple[str, Tuple[int, int, int]]:
    """按 OCR / 匹配结果派生标注徽标文本与底色。"""
    if t.get("ocr") and t["ocr"].get("raw_text"):
        ocr_d, raw_t, cls_k = t["ocr"]["decision"], t["ocr"]["raw_text"], t["class_name"]
        if cls_k in _OCR_SEMANTIC_COLORS:
            return f"{idx_str} [{cls_str}] OCR:{ocr_d['semantic_meaning']}", _OCR_SEMANTIC_COLORS[cls_k]
        if cls_k == "btn_battle":
            return f"{idx_str} [{cls_str}] OCR:'{raw_t}' ➜ {ocr_d.get('suggested_state') or 'State 0'}", (20, 70, 190)
        if cls_k == "slot_shop":
            strat = (ocr_d.get("matched_strategy") or ocr_d.get("matched_environment")) if ocr_d else None
            if strat:
                return f"{idx_str} [{cls_str}] 【{strat['title']}】 {strat['tier']}|权重:{strat['weight']}", (90, 40, 120)
            if t.get("match") and t["match"].get("similarity", 0) >= 0.70:
                m = t["match"]
                return f"{idx_str} [{cls_str}] {m['friendly_name']}({int(m['similarity'] * 100)}%) | OCR:'{raw_t[:12]}'", (90, 40, 120)
            return f"{idx_str} [{cls_str}] {ocr_d['semantic_meaning'][:28]}", (90, 40, 120)
        return f"{idx_str} [{cls_str}] OCR:'{raw_t}' | 置信:{conf_str}", (40, 40, 40)
    if t.get("match"):
        m = t["match"]
        bg_c = (20, 30, 70) if m.get("category") == "characters" else (60, 20, 70)
        return f"{idx_str} [{cls_str}] {m['friendly_name']} | 相似度:{int(m['similarity'] * 100)}% | 置信:{conf_str}", bg_c
    return f"{idx_str} [{cls_str}] 置信度:{conf_str}", (30, 30, 30)


def render_full_annotations(
    font_drawer: ChineseLabelDrawer, frame: np.ndarray, targets: List[Dict[str, Any]],
    cap_ms: float, yolo_ms: float, metric_ms: float, ocr_ms: float = 0.0, device_str: str = "cpu",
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
    text_items: List[Dict[str, Any]] = [{
        "text": hud_text, "pos": (18, 9), "font_size": 16,
        "bg_color": (35, 35, 45), "text_color": (0, 240, 255), "alpha": 0.0, "padding": 4,
    }]
    for t in targets:
        x1, y1, x2, y2 = t["box"]
        color = COLOR_PALETTE.get(t["class_id"], (200, 200, 200))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.drawMarker(annotated, (int(round(float(t["center"][0]))), int(round(float(t["center"][1])))), color, cv2.MARKER_CROSS, 10, 2)
        badge_text, bg_c = _badge_style(t, f"#{t['index']:02d}", t["cn_name"], f"{int(t['conf'] * 100)}%")
        text_items.append({
            "text": badge_text, "pos": (x1, max(banner_h + 2, y1 - 24)), "font_size": 14,
            "bg_color": bg_c, "text_color": (255, 255, 255), "alpha": 0.85, "padding": 4,
        })
    return font_drawer.draw_banner_texts_batch(annotated, text_items)


def _write_encoded_image(image: np.ndarray, path: Path, ext: str = ".png") -> bool:
    """编码并写入图像：cv2.imencode 失败时记录日志并返回 False，绝不写入空文件或静默跳过异常。"""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        logger.warning("图像为空，跳过写入: %s", path)
        return False
    try:
        ok, encoded = cv2.imencode(ext, image)
    except Exception as exc:
        logger.error("cv2.imencode 异常，跳过写入 %s: %s", path, exc)
        return False
    if not ok or encoded is None or int(getattr(encoded, "size", 0) or 0) <= 0:
        logger.error("cv2.imencode 编码失败，跳过写入: %s", path)
        return False
    try:
        encoded.tofile(str(path))
        return True
    except Exception as exc:
        logger.error("图像写入文件失败 %s: %s", path, exc)
        return False


def build_pair_comparison_card(
    font_drawer: ChineseLabelDrawer, crop_img: np.ndarray, gallery_img: np.ndarray,
    target_title: str, match_title: str, similarity: float, yolo_conf: float, save_path: Path,
) -> None:
    box_size, card_w, card_h = 180, 440, 270
    card = np.full((card_h, card_w, 3), 32, dtype=np.uint8)
    card = font_drawer.draw_banner_text(card, f"{target_title} <=> {match_title}", (16, 12), font_size=15, text_color=(0, 240, 255), alpha=0.0)
    card = font_drawer.draw_banner_text(card, f"相似度: {similarity*100:.1f}% | 置信度: {yolo_conf*100:.1f}%", (16, 38), font_size=13, text_color=(200, 220, 200), alpha=0.0)
    y_off, x1_off, x2_off = 68, 24, 236
    card[y_off:y_off + box_size, x1_off:x1_off + box_size] = fit_to_square(crop_img, box_size)
    card[y_off:y_off + box_size, x2_off:x2_off + box_size] = fit_to_square(gallery_img, box_size)
    cv2.rectangle(card, (x1_off, y_off), (x1_off + box_size, y_off + box_size), (80, 80, 80), 1)
    cv2.rectangle(card, (x2_off, y_off), (x2_off + box_size, y_off + box_size), (0, 200, 100), 2)
    cv2.putText(card, "<=>", (204, y_off + box_size // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
    card = font_drawer.draw_banner_text(card, "【截获切片】", (x1_off + 45, y_off + box_size + 4), font_size=12, text_color=(180, 180, 180), alpha=0.0)
    card = font_drawer.draw_banner_text(card, "【图库参考模板】", (x2_off + 35, y_off + box_size + 4), font_size=12, text_color=(0, 240, 120), alpha=0.0)
    _write_encoded_image(card, save_path)


def build_overview_comparison_board(font_drawer: ChineseLabelDrawer, records: List[Dict[str, Any]], save_path: Path) -> None:
    if not records:
        blank = np.full((120, 500, 3), 35, dtype=np.uint8)
        blank = font_drawer.draw_banner_text(blank, "本帧未检出需要匹配的卡槽或装备目标", (30, 45), font_size=16, text_color=(200, 200, 200), alpha=0.0)
        _write_encoded_image(blank, save_path)
        return
    row_h, board_w, header_h, thumb = 100, 920, 60, 76
    board = np.full((header_h + len(records) * row_h + 20, board_w, 3), 28, dtype=np.uint8)
    cv2.line(board, (20, header_h - 5), (board_w - 20, header_h - 5), (60, 60, 70), 1)
    text_items: List[Dict[str, Any]] = [{
        "text": f"星穹铁道视觉识别全要素比对矩阵总览 (共成功匹配 {len(records)} 个目标)",
        "pos": (20, 18), "font_size": 18, "text_color": (0, 240, 255), "alpha": 0.0,
    }]
    for i, r in enumerate(records):
        y_base = header_h + i * row_h
        if i % 2 == 1:
            board[y_base:y_base + row_h - 6, 15:board_w - 15] = (36, 36, 42)
        board[y_base + 8:y_base + 8 + thumb, 170:170 + thumb] = fit_to_square(r["crop_img"], thumb)
        board[y_base + 8:y_base + 8 + thumb, 280:280 + thumb] = fit_to_square(r["gallery_img"], thumb)
        cv2.rectangle(board, (170, y_base + 8), (170 + thumb, y_base + 8 + thumb), (80, 80, 80), 1)
        cv2.rectangle(board, (280, y_base + 8), (280 + thumb, y_base + 8 + thumb), (0, 220, 120), 2)
        cv2.putText(board, "=>", (252, y_base + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
        sim_val = r["similarity"]
        sim_color = (50, 240, 100) if sim_val >= 0.7 else ((50, 200, 255) if sim_val >= 0.5 else (100, 100, 255))
        text_items.extend([
            {"text": f"#{r['index']:02d} {r['cn_name']}", "pos": (24, y_base + 32), "font_size": 15, "text_color": (220, 220, 220), "alpha": 0.0},
            {"text": f"匹配模板: {r['friendly_name']}", "pos": (380, y_base + 18), "font_size": 16, "text_color": (0, 255, 180), "alpha": 0.0},
            {"text": f"度量相似度: {sim_val*100:.1f}%  |  YOLO置信度: {r['yolo_conf']*100:.1f}%  |  坐标: {r['box']}",
             "pos": (380, y_base + 48), "font_size": 13, "text_color": sim_color, "alpha": 0.0},
        ])
    board = font_drawer.draw_banner_texts_batch(board, text_items)
    _write_encoded_image(board, save_path)


_HTML_HEAD = (
    '<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n  <meta charset="UTF-8">\n'
    '  <title>视觉感知诊断报告 - {timestamp}</title>\n  <style>\n'
    '    body {{ font-family: sans-serif; background: #12141a; color: #e6e8ee; padding: 20px; }}\n'
    '    h1 {{ color: #3b82f6; }}\n    .stats {{ margin-bottom: 20px; color: #8892a4; }}\n'
    '    table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}\n'
    '    th, td {{ border: 1px solid #2c3240; padding: 8px 12px; text-align: left; }}\n'
    '    th {{ background: #1a1d26; color: #06b6d4; }}\n    tr:nth-child(even) {{ background: #161822; }}\n'
    '    a {{ color: #3b82f6; text-decoration: none; }}\n  </style>\n</head>\n<body>\n'
    '  <h1>视觉感知全要素诊断报告</h1>\n  <div class="stats">\n'
    '    时间: {datetime} | 来源: {source} | 总耗时: {total_ms:.1f}ms\n  </div>\n'
    '  <table>\n    <thead>\n      <tr>\n'
    '        <th>#</th><th>类别</th><th>置信度</th><th>匹配名称</th>\n'
    '        <th>相似度</th><th>产物链接</th><th>OCR 原文</th><th>语义与动作</th>\n'
    '      </tr>\n    </thead>\n    <tbody>\n      {table_body}\n    </tbody>\n  </table>\n</body>\n</html>\n'
)


def generate_html_report(session_dir: Path, meta: Dict[str, Any]) -> None:
    """生成 report.html 交互式单文件诊断报告"""
    p = Path(session_dir)
    p.mkdir(parents=True, exist_ok=True)
    esc = html_lib.escape
    rows = []
    for det in meta.get("detections", []):
        match = det.get("match") or {}
        ocr = det.get("ocr") or {}
        dec = ocr.get("decision") or {}
        links = [
            f'<a href="{esc(str(f))}" target="_blank">{esc(str(title))}</a>'
            for f, title in (
                (det.get("crop_file"), "切片"), (det.get("gallery_template_file"), "模板"),
                (det.get("comparison_card_file"), "对比卡"),
            )
            if f and (p / str(f)).is_file()
        ]
        rows.append(
            "<tr><td>" + esc(str(det.get("index", 0)))
            + "</td><td>" + esc(str(det.get("cn_name", det.get("class_name", "")))) + " (" + esc(str(det.get("class_name", ""))) + ")"
            + f"</td><td>{float(det.get('conf', 0.0)):.2f}"
            + "</td><td>" + esc(str(match.get("friendly_name") or det.get("name") or "-"))
            + f"</td><td>{float(match.get('similarity', det.get('similarity', 0.0))) * 100:.1f}%"
            + "</td><td>" + (" | ".join(links) if links else "-")
            + "</td><td>" + esc(str(ocr.get("raw_text") or ""))
            + "</td><td>" + esc(str(dec.get("semantic_meaning") or ""))
            + "<br><small>" + esc(str(dec.get("action_advice") or "")) + "</small></td></tr>"
        )
    table_body = "\n".join(rows) if rows else "<tr><td colspan='8'>未检测到有效目标</td></tr>"
    (p / "report.html").write_text(
        _HTML_HEAD.format(
            timestamp=esc(str(meta.get("timestamp", ""))), datetime=esc(str(meta.get("datetime", ""))),
            source=esc(str(meta.get("source", ""))), total_ms=float(meta.get("performance", {}).get("total_pipeline_ms", 0.0)),
            table_body=table_body,
        ),
        encoding="utf-8",
    )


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
    def draw_detections(owner: Any, frame: np.ndarray, detections: List[Dict[str, Any]], *args: Any, **kwargs: Any) -> np.ndarray:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame
        vis = frame.copy()
        drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.get("box", [0, 0, 0, 0])[:4]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), COLOR_PALETTE.get(int(det.get("class_id", 0)), (0, 255, 0)), 2)
            name = det.get("name") or det.get("cn_name") or det.get("class_name", "")
            conf, sim = float(det.get("conf", 0.0)), float(det.get("similarity", 0.0))
            label = f"{name} ({conf:.2f}|{sim:.2f})" if sim > 0 else f"{name} {conf:.2f}"
            vis = drawer.draw_banner_text(vis, label, (x1, max(0, y1 - 18)), font_size=14)
        return vis

    @staticmethod
    def render_full_annotations(owner: Any, frame: np.ndarray, targets: List[Dict[str, Any]],
                                capture_ms: float = 0.0, yolo_ms: float = 0.0, metric_ms: float = 0.0,
                                ocr_ms: float = 0.0) -> np.ndarray:
        drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
        return render_full_annotations(drawer, frame, targets, capture_ms, yolo_ms, metric_ms, ocr_ms,
                                       device_str=getattr(owner, "device", "cpu"))

    @classmethod
    def process_and_identify(
        cls, owner: Any, frame: Optional[np.ndarray], source_name: str = "capture", capture_ms: float = 0.0,
        fast_mode: bool = False, save_session: Optional[bool] = None,
        write_preview_file: Optional[bool] = None, render_annotations: bool = True,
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
            yolo_ms, metric_ms, ocr_ms = pipeline_ms, 0.0, 0.0
        detections = raw_result.get("detections", [])
        w, h = raw_result.get("resolution", (frame.shape[1], frame.shape[0]))
        targets = [{**det, "index": i} for i, det in enumerate(detections, 1)]
        should_save = getattr(owner, "save_session_default", False) if save_session is None else bool(save_session)
        should_write_preview = (
            bool(getattr(owner, "write_preview_default", True)) if write_preview_file is None else bool(write_preview_file)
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
            "source": source_name, "timestamp": timestamp, "datetime": now.isoformat(),
            "resolution": {"width": w, "height": h},
            "performance": {
                "capture_ms": capture_ms, "yolo_infer_ms": round(yolo_ms, 3),
                "deep_metric_ms": round(metric_ms, 3), "ocr_infer_ms": round(ocr_ms, 3),
                "total_pipeline_ms": round(pipeline_ms + capture_ms, 3),
            },
            "timing_ms": {"yolo_ms": round(yolo_ms, 3), "metric_ms": round(metric_ms, 3), "ocr_ms": round(ocr_ms, 3)},
            "detections": targets,
            "ocr_results": raw_result.get("ocr_results", []),
            "extra_info": extra_info,
            "raw_frame": frame,
            "annotated_frame": annotated_frame,
            "session_dir": "", "report_path": "", "annotated_path": "",
        }
        if should_save:
            session_dir = owner.output_base / "sessions" / f"session_{timestamp}"
            for sub in ("crops", "matched_gallery", "comparisons"):
                (session_dir / sub).mkdir(parents=True, exist_ok=True)
            ann_path = session_dir / "annotated_capture.png"
            _write_encoded_image(frame, session_dir / "raw_capture.png")
            ann_ok = _write_encoded_image(annotated_frame, ann_path)
            drawer = getattr(owner, "font_drawer", None) or ChineseLabelDrawer()
            records: List[Dict[str, Any]] = []
            for t in targets:
                idx = t["index"]
                x1, y1, x2, y2 = t["box"]
                crop = frame[y1:y2, x1:x2]
                if crop.size <= 0:
                    continue
                crop_rel = f"crops/{idx:02d}_{t['class_name']}.png"
                _write_encoded_image(crop, session_dir / crop_rel)
                t["crop_file"] = crop_rel
                m_info = t.get("match") or {}
                tmpl_p = m_info.get("template_path", "") if isinstance(m_info, dict) else ""
                gal_img = imread_unicode(tmpl_p) if tmpl_p and Path(tmpl_p).exists() else None
                if gal_img is None or gal_img.size == 0:
                    gal_img = np.full_like(crop, 128)
                gal_rel = f"matched_gallery/{idx:02d}_gallery.png"
                _write_encoded_image(gal_img, session_dir / gal_rel)
                t["gallery_template_file"] = gal_rel
                comp_rel = f"comparisons/{idx:02d}_comparison.png"
                build_pair_comparison_card(drawer, crop, gal_img, t.get("name") or t.get("cn_name") or "",
                                           t.get("name") or "-", float(t.get("similarity", 0.0)),
                                           float(t.get("conf", 0.0)), session_dir / comp_rel)
                t["comparison_card_file"] = comp_rel
                records.append({
                    "index": idx, "cn_name": t.get("cn_name", ""), "crop_img": crop, "gallery_img": gal_img,
                    "friendly_name": t.get("name") or "-", "similarity": float(t.get("similarity", 0.0)),
                    "yolo_conf": float(t.get("conf", 0.0)), "box": t.get("box", [0, 0, 0, 0]),
                })
            build_overview_comparison_board(drawer, records, session_dir / "overview_comparison_board.png")
            generate_html_report(session_dir, report)
            report["session_dir"] = str(session_dir)
            report["report_path"] = str(session_dir / "report.html")
            report["annotated_path"] = str(ann_path) if ann_ok else ""
        elif should_write_preview:
            preview_path = owner.output_base / "live_preview.jpg"
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            report["annotated_path"] = str(preview_path) if _write_encoded_image(annotated_frame, preview_path, ".jpg") else ""
        return report


__all__ = [
    "COLOR_PALETTE", "ChineseLabelDrawer", "put_chinese_text", "get_default_label_drawer",
    "fit_to_square", "render_full_annotations", "build_pair_comparison_card",
    "build_overview_comparison_board", "generate_html_report", "print_terminal_summary",
    "encode_frame_to_bytes_io", "FrameReporter",
]
