# -*- coding: utf-8 -*-
"""
tools/parse_settlement_screenshots.py - 货币战争结算界面批量解析器

从任意 16:9 游戏结算截图（单张或整个文件夹）自动提取结构化对局归档 JSONL：
- 对局结果（胜利/失败）、评级（SSS/SS/S/A/B/C）、模式（标准博弈/超频博弈）、职级与剩余生命值；
- 4 个敌方词缀（RapidOCR）；
- 3 个位面首领头像（匹配 `assets/templates/bosses/` 全量 23 位首领头像库）；
- 本局奇遇伙伴（RapidOCR）；
- 「我的阵容」最多 18 名角色：
  - 角色名（DeepMetric 角色图库）
  - 星级 1~4★（复用 `StarTemplateRecognizer` 双色四芒星模板）
  - 试用标记（检测右上角红色「试用」徽标）
  - 前后排位置（解析右上角双格黑白站位图标）
  - 穿戴装备（自适应居中检测 1/2/3 格，复用 DeepMetric 装备图库）

用法：
  python tools/parse_settlement_screenshots.py <图片或目录路径> [--out data/ml/user_settlement_matches.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.perception._recognizer.star_recognizer import StarTemplateRecognizer
from core.season.manager import get_season_manager

BOSS_AVATAR_DIR = PROJECT_ROOT / "assets" / "templates" / "bosses"
DEFAULT_OUT_JSONL = PROJECT_ROOT / "data" / "ml" / "user_settlement_matches.jsonl"

# 归一化结算页区域布局（在 1024x532 / 1024x538 及任意 16:9 分辨率下通用）
BOSS_CIRCLE_ROIS: Tuple[Tuple[float, float, float, float], ...] = (
    (0.070, 0.802, 0.143, 0.942),
    (0.151, 0.802, 0.224, 0.942),
    (0.232, 0.802, 0.305, 0.942),
)
AFFIX_ROIS: Tuple[Tuple[float, float, float, float], ...] = (
    (0.025, 0.600, 0.184, 0.660),
    (0.186, 0.600, 0.338, 0.660),
    (0.025, 0.665, 0.184, 0.725),
    (0.186, 0.665, 0.338, 0.725),
)
LINEUP_COL_X0 = 0.3715
LINEUP_COL_STEP = 0.0670
LINEUP_CARD_W = 0.0612
LINEUP_ROWS: Tuple[Tuple[float, float, float, float], ...] = (
    (0.392, 0.522, 0.525, 0.563),
    (0.583, 0.713, 0.716, 0.754),
)


def _locate_settlement_panel(img: np.ndarray) -> np.ndarray:
    """
    自动兼容三种结算截图：
    1. 整窗 16:9 历史结算页（四周蓝紫色宇宙底图，中央深灰结算卡片）；
    2. 整窗 16:9 对局胜利/职级晋升结算页（四周金黄色胜利底图，中央深灰结算卡片）；
    3. 已紧裁切好的结算卡片本体（直接原样返回）。
    """
    h, w = img.shape[:2]
    # 采样整图左上角与右上角外沿（整窗结算页必为亮蓝紫或亮金黄背景；已紧裁切的卡片左上方必为深灰底 < 65）
    tl_bg = img[int(h * 0.08) : int(h * 0.14), int(w * 0.02) : int(w * 0.10)].reshape(-1, 3).astype(np.float32)
    tr_bg = img[int(h * 0.08) : int(h * 0.14), int(w * 0.90) : int(w * 0.98)].reshape(-1, 3).astype(np.float32)
    top_bg = np.concatenate([tl_bg, tr_bg], axis=0)
    b_minus_r = float((top_bg[:, 0] - top_bg[:, 2]).mean())
    r_minus_b = float((top_bg[:, 2] - top_bg[:, 0]).mean())
    tl_max = float(tl_bg.max(axis=1).mean())
    tr_max = float(tr_bg.max(axis=1).mean())

    is_blue_outer = b_minus_r >= 25.0
    is_gold_outer = (r_minus_b >= 22.0) and (tl_max >= 85.0) and (tr_max >= 85.0)
    if not (is_blue_outer or is_gold_outer):
        return img

    # 定位深灰结算卡片左右外沿：蓝紫历史页取中上部；金黄胜利页避开左侧金色 SSS 大字，改取中下部 y ∈ [0.58h, 0.78h]
    if is_blue_outer:
        mid = img[int(h * 0.32) : int(h * 0.56), :, :].astype(np.int16)
        is_card_px = (mid[:, :, 0] - mid[:, :, 2]) < 18
    else:
        mid = img[int(h * 0.58) : int(h * 0.78), :, :].astype(np.int16)
        is_card_px = ((mid[:, :, 2] - mid[:, :, 0]) < 28) | (mid.max(axis=2) < 68)
    x_min_bound, x_max_bound = int(w * 0.05), int(w * 0.95)
    card_col = is_card_px.mean(axis=0)[x_min_bound:x_max_bound] > 0.55
    best_s, best_e = 0, 0
    cur_s = -1
    gap = 0
    for idx, flag in enumerate(card_col):
        if flag:
            if cur_s < 0:
                cur_s = idx
            gap = 0
            if (idx - cur_s + 1) > (best_e - best_s):
                best_s, best_e = cur_s, idx + 1
        elif cur_s >= 0:
            gap += 1
            if gap > max(6, int(w * 0.005)):
                cur_s = -1
    if (best_e - best_s) >= int(w * 0.50):
        x1, x2 = x_min_bound + best_s, x_min_bound + best_e
        card_w = x2 - x1
        # 从 y=0.08h 向下扫描卡片左半区（避开右上金黄色「职级晋升」横幅，左侧标题区恒为深灰！）
        top_band = img[int(h * 0.08) : int(h * 0.40), x1 + int(card_w * 0.04) : x1 + int(card_w * 0.32), :].astype(np.int16)
        if is_blue_outer:
            row_card = ((top_band[:, :, 0] - top_band[:, :, 2]) < 22).mean(axis=1)
        else:
            row_card = (top_band.max(axis=2) < 75).mean(axis=1)
        ys = np.where(row_card > 0.50)[0]
        if len(ys) > 0:
            y_card_top = int(h * 0.08) + int(ys.min())
            # 与 1024x538 基准结算卡（W/H = 1.9033，卡片顶边距裁切顶边 0.008*H）精确对齐
            panel_h = int(round(card_w / 1.9033))
            y1 = max(0, y_card_top - int(round(0.008 * panel_h)))
            y2 = min(h, y1 + panel_h)
            return img[y1:y2, x1:x2]

    # 兜底：标准 16:9 居中结算卡比例
    x1, x2 = int(w * 0.1405), int(w * 0.8618)
    panel_h = int(round((x2 - x1) / 1.9033))
    y1 = max(0, int(h * 0.1934))
    y2 = min(h, y1 + panel_h)
    return img[y1:y2, x1:x2]


def _crop_norm(img: np.ndarray, box: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(round(box[0] * w))))
    y1 = max(0, min(h - 1, int(round(box[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(box[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(box[3] * h))))
    return img[y1:y2, x1:x2]


def _is_non_empty_card(card_bgr: np.ndarray) -> bool:
    """判断「我的阵容」网格槽位是否放有角色（空槽位为暗灰底色，方差极低）。"""
    if card_bgr is None or card_bgr.size == 0:
        return False
    h, w = card_bgr.shape[:2]
    center = card_bgr[int(h * 0.12) : int(h * 0.85), int(w * 0.12) : int(w * 0.88)]
    if center.size == 0:
        return False
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) > 42.0 and float(gray.std()) > 22.0


def _detect_trial_badge(card_bgr: np.ndarray) -> bool:
    """检测角色卡片右中上方的红色「试用」徽标。"""
    h, w = card_bgr.shape[:2]
    roi = card_bgr[int(h * 0.20) : int(h * 0.50), int(w * 0.48) : int(w * 0.98)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    r1 = cv2.inRange(hsv, np.array([0, 110, 100]), np.array([12, 255, 255]))
    r2 = cv2.inRange(hsv, np.array([165, 110, 100]), np.array([180, 255, 255]))
    red_ratio = float(np.count_nonzero(r1 | r2)) / float(max(1, roi.shape[0] * roi.shape[1]))
    return red_ratio >= 0.12


def _detect_row_badge(card_bgr: np.ndarray) -> str:
    """检测角色卡片右上角双格黑白前后排图标（上白=front，下白=back，双白=flex）。"""
    h, w = card_bgr.shape[:2]
    # 右上角黑底白格区（在 1024x532 结算卡片中约为 x∈[0.80,0.94], y∈[0.04,0.28]）
    top_sq = card_bgr[int(h * 0.04) : int(h * 0.14), int(w * 0.80) : int(w * 0.94)]
    bot_sq = card_bgr[int(h * 0.16) : int(h * 0.26), int(w * 0.80) : int(w * 0.94)]
    if top_sq.size == 0 or bot_sq.size == 0:
        return "unknown"
    top_bright = float(np.percentile(cv2.cvtColor(top_sq, cv2.COLOR_BGR2GRAY), 80))
    bot_bright = float(np.percentile(cv2.cvtColor(bot_sq, cv2.COLOR_BGR2GRAY), 80))
    top_on = top_bright > 140.0
    bot_on = bot_bright > 140.0
    if top_on and bot_on:
        return "flex"
    if top_on:
        return "front"
    if bot_on:
        return "back"
    return "unknown"


def _extract_item_crops_under_card(strip_bgr: np.ndarray) -> List[np.ndarray]:
    """
    从角色卡片正下方装备条中自适应分割出 0~3 个正方形装备图标（支持 1 居中 / 2 居中 / 3 满排）。
    """
    if strip_bgr is None or strip_bgr.size == 0:
        return []
    sh, sw = strip_bgr.shape[:2]
    if sh < 8 or sw < 16:
        return []
    icon_w = max(8, int(round(sw / 3.0)))

    # 检测 3 种合法布局（3 满排 / 2 居中 / 1 居中）各自的槽位中心亮度与边缘能量
    def _slot_energy(x1: int, x2: int) -> float:
        sub = strip_bgr[:, max(0, x1) : min(sw, x2)]
        if sub.size == 0:
            return 0.0
        g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        return float(g.mean()) * 0.6 + float(g.std()) * 1.0

    # 先查 3 槽布局（左/中/右）
    s3 = [
        (0, icon_w),
        (icon_w, min(sw, 2 * icon_w)),
        (min(sw, 2 * icon_w), sw),
    ]
    e3 = [_slot_energy(a, b) for a, b in s3]
    thresh = 52.0
    # 若 3 个槽全部有明显内容 -> 3 件装备
    if all(e >= thresh for e in e3):
        return [strip_bgr[:, a:b] for a, b in s3]

    # 若中间空而左右不空不合逻辑，优先对比 2 居中布局 vs 1 居中布局
    mid_x = sw // 2
    s2 = [
        (max(0, mid_x - icon_w), mid_x),
        (mid_x, min(sw, mid_x + icon_w)),
    ]
    e2 = [_slot_energy(a, b) for a, b in s2]
    s1 = (max(0, mid_x - icon_w // 2), min(sw, mid_x + icon_w // 2))
    e1 = _slot_energy(s1[0], s1[1])

    # 若 2 居中两格均有明显图标，且左右边缘留白较暗 -> 2 件装备
    left_margin = _slot_energy(0, max(1, s2[0][0])) if s2[0][0] >= 3 else 0.0
    right_margin = _slot_energy(min(sw - 1, s2[1][1]), sw) if (sw - s2[1][1]) >= 3 else 0.0
    if all(e >= thresh for e in e2) and max(left_margin, right_margin) < thresh:
        # 区分 1 居中（中心极亮但左右半侧偏暗）vs 2 居中
        left_half = _slot_energy(s2[0][0], s2[0][0] + icon_w // 2)
        right_half = _slot_energy(s2[1][1] - icon_w // 2, s2[1][1])
        if min(left_half, right_half) >= thresh * 0.85:
            return [strip_bgr[:, a:b] for a, b in s2]

    if e1 >= thresh:
        return [strip_bgr[:, s1[0] : s1[1]]]

    # 兜底：返回 3 槽中超过阈值的非空槽
    return [strip_bgr[:, a:b] for (a, b), e in zip(s3, e3) if e >= thresh]


class BossAvatarMatcher:
    """使用 `assets/templates/bosses/` 全量 23 位首领头像，结合 DeepMetric 向量与 Lab/结构相似度识别圆形首领头像。"""

    def __init__(self, avatar_dir: Path = BOSS_AVATAR_DIR, metric_engine: Optional[Any] = None) -> None:
        self.avatar_dir = Path(avatar_dir)
        self.metric_engine = metric_engine
        self._entries: List[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray]]] = []
        self._load_avatars()

    @staticmethod
    def _prep_circular(bgr: np.ndarray, size: int = 96) -> Tuple[np.ndarray, np.ndarray]:
        resized = cv2.resize(bgr[:, :, :3], (size, size), interpolation=cv2.INTER_AREA)
        yy, xx = np.mgrid[0:size, 0:size]
        r = size * 0.44
        c = (size - 1) * 0.5
        cmask = (((xx - c) ** 2 + (yy - c) ** 2) <= (r * r)).astype(np.uint8) * 255
        # 圆形区域外置黑，避免不同背景边框干扰
        masked_bgr = np.where(cmask[:, :, None] > 0, resized, 0)
        hsv = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], cmask, [24, 16], [0, 180, 0, 256]).ravel().astype(np.float32)
        norm = float(np.linalg.norm(hist))
        if norm > 1e-6:
            hist /= norm
        return masked_bgr, hist

    def _embed(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        me = self.metric_engine
        if me is None:
            return None
        for meth in ("extract_embedding", "encode_image", "embed_crop"):
            fn = getattr(me, meth, None)
            if callable(fn):
                try:
                    vec = fn(bgr)
                    if vec is not None:
                        v = np.asarray(vec, dtype=np.float32).ravel()
                        n = float(np.linalg.norm(v))
                        return (v / n) if n > 1e-6 else None
                except Exception:
                    pass
        return None

    def _load_avatars(self) -> None:
        manifest_p = self.avatar_dir / "manifest.json"
        if not manifest_p.is_file():
            return
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        for bname, info in manifest.items():
            fp = self.avatar_dir / info["file"]
            if not fp.is_file():
                continue
            im = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            if im.ndim == 3 and im.shape[2] == 4:
                # 透明背景合到深暗底色（与结算界面圆形底色一致）
                a = im[:, :, 3:4].astype(np.float32) / 255.0
                bg = np.full_like(im[:, :, :3], 24, dtype=np.float32)
                bgr = np.clip(im[:, :, :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
            else:
                bgr = im[:, :, :3]
            mbgr, hist = self._prep_circular(bgr)
            emb = self._embed(mbgr)
            self._entries.append((bname, mbgr, hist, emb))

    def match(self, crop_bgr: np.ndarray) -> Tuple[Optional[str], float]:
        if not self._entries or crop_bgr is None or crop_bgr.size == 0:
            return None, 0.0
        q_bgr, q_hist = self._prep_circular(crop_bgr)
        q_gray = cv2.cvtColor(q_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        q_emb = self._embed(q_bgr)

        best_name: Optional[str] = None
        best_score = -1.0
        for bname, t_bgr, t_hist, t_emb in self._entries:
            hist_sim = float(np.dot(q_hist, t_hist))
            # 多尺度中心裁剪模板相关（抵御圆形头像轻微缩放差异）
            best_tm = 0.0
            for crop_r in (1.0, 0.88, 0.78):
                sz = int(round(96 * crop_r))
                pad = (96 - sz) // 2
                sub_t = cv2.resize(t_bgr[pad : pad + sz, pad : pad + sz], (96, 96), interpolation=cv2.INTER_AREA)
                tm_bgr = float(cv2.matchTemplate(q_bgr, sub_t, cv2.TM_CCOEFF_NORMED)[0, 0])
                sub_g = cv2.cvtColor(sub_t, cv2.COLOR_BGR2GRAY).astype(np.float32)
                tm_g = float(cv2.matchTemplate(q_gray, sub_g, cv2.TM_CCOEFF_NORMED)[0, 0])
                best_tm = max(best_tm, 0.55 * max(0.0, tm_bgr) + 0.45 * max(0.0, tm_g))

            if q_emb is not None and t_emb is not None:
                emb_sim = float(np.dot(q_emb, t_emb))
                score = 0.45 * emb_sim + 0.35 * best_tm + 0.20 * hist_sim
            else:
                score = 0.65 * best_tm + 0.35 * hist_sim

            if score > best_score:
                best_score = score
                best_name = bname

        if best_score < 0.25:
            return None, round(max(0.0, best_score), 4)
        return best_name, round(best_score, 4)


class SettlementScreenshotParser:
    """结算截图批量解析引擎。"""

    def __init__(self) -> None:
        from core.perception.recognizer import LiveGameRecognizer

        # 复用已有 DeepMetric + RapidOCR 实例，避免重复初始化
        self._rec = LiveGameRecognizer()
        self.metric_engine = getattr(self._rec, "metric_engine", None)
        self.ocr_engine = getattr(self._rec, "ocr_engine", None)
        self.season_mgr = get_season_manager()
        self.star_rec = StarTemplateRecognizer.get_default()
        self.boss_matcher = BossAvatarMatcher(metric_engine=self.metric_engine)

    def _ocr_text(self, roi: np.ndarray) -> str:
        if self.ocr_engine is None or roi is None or roi.size == 0:
            return ""
        try:
            # 放大 2 倍提升 1024px 截图中小字 OCR 准确率
            h, w = roi.shape[:2]
            if min(h, w) < 120:
                roi = cv2.resize(roi, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
            res = self.ocr_engine.ocr(roi)
            # 兼容 RapidOCR 返回 (results, elapse) 或 list[[box, text, conf]] 或 list[dict]
            if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (list, tuple)):
                res = res[0]
            if isinstance(res, str):
                return res.strip()
            parts: List[str] = []
            if isinstance(res, (list, tuple)):
                for item in res:
                    if isinstance(item, dict) and item.get("text"):
                        parts.append(str(item["text"]).strip())
                    elif isinstance(item, (list, tuple)):
                        if len(item) >= 2 and isinstance(item[1], str):
                            parts.append(item[1].strip())
                        elif len(item) >= 2 and isinstance(item[1], (list, tuple)) and item[1] and isinstance(item[1][0], str):
                            parts.append(item[1][0].strip())
                        elif len(item) >= 1 and isinstance(item[0], str):
                            parts.append(item[0].strip())
                    elif isinstance(item, str):
                        parts.append(item.strip())
            return " ".join(p for p in parts if p)
        except Exception:
            return ""

    def parse_image(self, image_path: Path) -> Dict[str, Any]:
        raw_img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw_img is None:
            raise FileNotFoundError(f"无法读取结算截图: {image_path}")
        img = _locate_settlement_panel(raw_img)

        # 1. 对局胜负 / 评级 / 模式 / 职级 / 剩余血量 / 伙伴
        left_top_txt = self._ocr_text(_crop_norm(img, (0.04, 0.04, 0.34, 0.56)))
        # 评级大字（SSS/SS/S/A/B/C）字号极大，单独缩放到标准行高识别更稳
        grade_roi = _crop_norm(img, (0.04, 0.14, 0.32, 0.44))
        if grade_roi.size > 0 and grade_roi.shape[0] > 140:
            scale = 120.0 / float(grade_roi.shape[0])
            grade_roi = cv2.resize(
                grade_roi,
                (max(32, int(round(grade_roi.shape[1] * scale))), 120),
                interpolation=cv2.INTER_AREA,
            )
        grade_txt = self._ocr_text(grade_roi)
        hp_txt = self._ocr_text(_crop_norm(img, (0.78, 0.02, 0.99, 0.11)))
        partner_txt = self._ocr_text(_crop_norm(img, (0.36, 0.14, 0.52, 0.30)))

        m_hp = re.search(r"(\d{1,3})", hp_txt)
        final_hp = int(m_hp.group(1)) if m_hp else None
        if "失败" in left_top_txt:
            result = "defeat"
        elif "未完成" in left_top_txt:
            # 货币战争被打死归零时结算页显示「对局未完成 + 小队生命值 0」，属于明确的败局负样本
            result = "defeat" if (final_hp is not None and final_hp == 0) else "incomplete"
        else:
            result = "victory"
        mode = "超频博弈" if "超频" in left_top_txt else "标准博弈"
        grade_candidates = [
            m.group(1)
            for txt in (left_top_txt, grade_txt)
            for m in re.finditer(r"\b(SSS|SS|S|A|B|C)\b", txt)
        ]
        # 优先取最长匹配（避免放大/缩小后把 SSS 漏识别成单个 S）
        grade = max(grade_candidates, key=len) if grade_candidates else ""
        m_rank = re.search(r"(A[1-9]\s*[\u4e00-\u9fa5]+\d*)", left_top_txt)
        rank_text = m_rank.group(1).strip() if m_rank else ""
        partner = re.sub(r"本?局奇遇", "", partner_txt).strip()

        # 2. 4 个敌方词缀
        enemy_affixes: List[str] = []
        for abox in AFFIX_ROIS:
            txt = self._ocr_text(_crop_norm(img, abox))
            txt = re.sub(r"^[^\u4e00-\u9fa5A-Za-z0-9]+", "", txt).strip()
            if txt:
                enemy_affixes.append(txt)

        # 3. 3 个位面首领头像识别
        match_bosses: List[Optional[str]] = []
        boss_scores: List[float] = []
        for bbox in BOSS_CIRCLE_ROIS:
            b_name, b_sc = self.boss_matcher.match(_crop_norm(img, bbox))
            match_bosses.append(b_name)
            boss_scores.append(b_sc)

        # 4. 「我的阵容」角色 + 星级 + 试用 + 站位 + 装备
        card_crops: List[np.ndarray] = []
        card_meta: List[Tuple[int, int, np.ndarray]] = []  # (row, col, item_strip)
        for r_idx, (cy1, cy2, iy1, iy2) in enumerate(LINEUP_ROWS):
            for c_idx in range(9):
                cx1 = LINEUP_COL_X0 + c_idx * LINEUP_COL_STEP
                cx2 = cx1 + LINEUP_CARD_W
                card = _crop_norm(img, (cx1, cy1, cx2, cy2))
                if not _is_non_empty_card(card):
                    continue
                strip = _crop_norm(img, (cx1, iy1, cx2, iy2))
                card_crops.append(card)
                card_meta.append((r_idx, c_idx, strip))

        # 批量查角色 DeepMetric
        role_matches: List[List[Dict[str, Any]]] = []
        if card_crops and self.metric_engine is not None:
            role_matches = self.metric_engine.query_batch(
                card_crops,
                categories=["characters"] * len(card_crops),
                top_k=3,
                min_similarity=0.30,
                multiscale=True,
                aggregate_canonical=True,
            )

        # 收集所有装备小图批量查 DeepMetric
        all_item_crops: List[np.ndarray] = []
        item_owner_slices: List[Tuple[int, int]] = []
        for _, _, strip in card_meta:
            sub_items = _extract_item_crops_under_card(strip)
            st_i = len(all_item_crops)
            all_item_crops.extend(sub_items)
            item_owner_slices.append((st_i, len(all_item_crops)))

        item_matches: List[List[Dict[str, Any]]] = []
        if all_item_crops and self.metric_engine is not None:
            item_matches = self.metric_engine.query_batch(
                all_item_crops,
                categories=["items"] * len(all_item_crops),
                top_k=2,
                min_similarity=0.35,
                multiscale=True,
                aggregate_canonical=True,
            )

        lineup: List[Dict[str, Any]] = []
        for idx, card in enumerate(card_crops):
            q_res = role_matches[idx] if idx < len(role_matches) else []
            role_name = ""
            role_sim = 0.0
            if q_res:
                raw_n = str(q_res[0].get("canonical_name") or q_res[0].get("name") or "")
                role_sim = round(float(q_res[0].get("similarity", 0.0)), 4)
                if role_sim >= 0.52:
                    role_name = self.season_mgr.resolve_character_name(raw_n) or raw_n
                else:
                    # 召唤物 / 佩佩 / 奇美拉等非角色槽位相似度 < 0.52，避免误归类为角色
                    role_name = "未知/召唤物"

            # 放大到 138x166 复用去背景 1~4★ 双色星级识别器
            card_std = cv2.resize(card, (138, 166), interpolation=cv2.INTER_CUBIC)
            star_est = self.star_rec.estimate_from_slot_crop(card_std)
            is_trial = _detect_trial_badge(card)
            row_badge = _detect_row_badge(card)

            st_i, ed_i = item_owner_slices[idx]
            equips: List[str] = []
            for ii in range(st_i, ed_i):
                iq = item_matches[ii] if ii < len(item_matches) else []
                if iq:
                    iraw = str(iq[0].get("canonical_name") or iq[0].get("name") or "")
                    iname = self.season_mgr.resolve_equipment_name(iraw) or iraw
                    if iname and iname.lower() != "empty":
                        equips.append(iname)

            lineup.append({
                "role": role_name,
                "role_sim": role_sim,
                "star": int(star_est.star),
                "star_conf": float(star_est.confidence),
                "is_trial": is_trial,
                "row_badge": row_badge,
                "equipments": equips,
            })

        return {
            "source_image": image_path.name,
            "result": result,
            "grade": grade,
            "mode": mode,
            "rank_text": rank_text,
            "final_hp": final_hp,
            "partner": partner,
            "enemy_affixes": enemy_affixes,
            "match_bosses": match_bosses,
            "boss_match_scores": boss_scores,
            "lineup": lineup,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="批量解析货币战争对局结算截图为结构化 JSONL")
    p.add_argument("inputs", nargs="+", help="结算截图文件或文件夹路径")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT_JSONL), help="输出 JSONL 路径")
    args = p.parse_args(argv)

    images: List[Path] = []
    for raw in args.inputs:
        pt = Path(raw)
        if pt.is_dir():
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                images.extend(sorted(pt.glob(ext)))
        elif pt.is_file():
            images.append(pt)
    if not images:
        print("ERROR: 未找到任何结算截图")
        return 1

    parser = SettlementScreenshotParser()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for img_p in images:
        rec = parser.parse_image(img_p)
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False, indent=2))

    with out_p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Done] 已解析 {len(records)} 张结算截图 -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
