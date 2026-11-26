# -*- coding: utf-8 -*-
"""参考实现：用于"改造前后等价"类测试的对照基线（不参与生产代码）。"""
from __future__ import annotations

import difflib
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


def reference_draw_banner_texts(drawer, bgr_img: np.ndarray, items: List[Dict[str, Any]]) -> np.ndarray:
    """改造前的整帧标注实现（逐行照抄，作为像素级等价对照）"""
    ih, iw = bgr_img.shape[:2]
    for it in items:
        alpha = it.get("alpha", 0.82)
        text = it.get("text", "")
        if alpha <= 0.0 or not text:
            continue
        x, y = it.get("pos", (0, 0))
        font_size = it.get("font_size", 18)
        padding = it.get("padding", 4)
        bg_color = it.get("bg_color", (0, 0, 0))
        tw, th = drawer.get_text_size(text, font_size)
        x1, y1 = max(0, x - padding), max(0, y - padding)
        x2, y2 = min(iw, x + tw + padding * 2), min(ih, y + th + padding * 2)
        if x2 > x1 and y2 > y1:
            overlay = bgr_img[y1:y2, x1:x2].copy()
            bg_rect = np.full_like(overlay, bg_color, dtype=np.uint8)
            cv2.addWeighted(bg_rect, alpha, overlay, 1.0 - alpha, 0, overlay)
            bgr_img[y1:y2, x1:x2] = overlay

    img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    for it in items:
        text = it.get("text", "")
        if not text:
            continue
        pos = it.get("pos", (0, 0))
        font_size = it.get("font_size", 18)
        text_color = it.get("text_color", (255, 255, 255))
        font = drawer.get_font(font_size)
        draw.text(pos, text, font=font, fill=(text_color[2], text_color[1], text_color[0]))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def reference_fuzzy_match(entries: Dict[str, Dict[str, Any]],
                          clean_titles: List[Tuple[str, str]],
                          desc_cache: List[Tuple[str, str]],
                          raw_text: str,
                          tokens: Optional[List[Dict[str, Any]]] = None):
    """改造前 FuzzyCardMatcher.match 的完整参考实现（含四级匹配）"""
    from core.season.fuzzy_matcher import normalize_card_text

    if not entries:
        return None, 0.0

    clean_text = normalize_card_text(raw_text)
    token_texts: List[str] = []
    for t in tokens or []:
        txt = t.get("text", "").strip() if isinstance(t, dict) else str(t).strip()
        if txt:
            clean_tok = normalize_card_text(txt)
            if clean_tok:
                token_texts.append(clean_tok)

    for t_str in token_texts:
        if t_str in entries:
            item = entries[t_str].copy()
            item["title"] = t_str
            item["match_type"] = "exact_token"
            return item, 1.0

    for title, clean_title in clean_titles:
        if len(clean_title) >= 2:
            if clean_title in clean_text or any(clean_title in t_str for t_str in token_texts):
                item = entries[title].copy()
                item["title"] = title
                item["match_type"] = "substring"
                return item, 0.95

    candidate_tokens = token_texts[:3] if token_texts else [clean_text[:12]]
    best_title, best_score = None, 0.0
    for cand in candidate_tokens:
        if len(cand) < 2:
            continue
        for title, clean_title in clean_titles:
            ratio = difflib.SequenceMatcher(None, cand, clean_title).ratio()
            if ratio > best_score and ratio >= 0.70:
                best_score = ratio
                best_title = title

    if best_title and best_score >= 0.70:
        item = entries[best_title].copy()
        item["title"] = best_title
        item["match_type"] = "fuzzy"
        item["fuzzy_score"] = round(best_score, 3)
        return item, round(best_score, 3)

    # 4. Stage 4: 描述特征词交叉匹配 (Description Cross-check)
    for title, norm_desc in desc_cache:
        if len(norm_desc) >= 8:
            desc_sub = norm_desc[:12]
            if desc_sub and desc_sub in clean_text:
                item = entries[title].copy()
                item["title"] = title
                item["match_type"] = "description_sub"
                return item, 0.85
            if len(clean_text) >= 8 and clean_text in norm_desc:
                item = entries[title].copy()
                item["title"] = title
                item["match_type"] = "description_contains"
                return item, 0.82
    return None, 0.0
