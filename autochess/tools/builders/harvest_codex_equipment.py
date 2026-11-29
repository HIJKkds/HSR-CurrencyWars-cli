# -*- coding: utf-8 -*-
"""
tools/builders/harvest_codex_equipment.py - 合规游戏内装备图鉴右侧详情框采集与解析工具

严格合规声明：
  - 不读取游戏内存、不注入/Hook、不拆包解密客户端文件、不抓包；
  - 默认采用「纯被动截屏监听模式 (--watch)」：零鼠标/键盘模拟输入，仅观察游戏窗口右侧
    详情面板画面变化，用户手动点选图鉴装备时自动稳定抓帧并离线解析。

仅采集与输出以下三项核心数据（不解析、不写入任何合成树/合成公式）：
  1. 装备图标（裁剪保存至 captures/codex_equipment_raw/icons/<装备名>.png）
  2. 装备名（RapidOCR 解析 + 本地装备名库轻微纠错）
  3. 官方适配/推荐角色（基于 61 位 S2 角色透明原画 PNG 的 Alpha 前景掩码匹配，
     同时生成反向索引 by_character: 角色名 -> [装备名列表]）

输出文件：
  - data/equipment_codex_official.json
  - captures/codex_equipment_review.html（可视化人工校对页，低置信度头像自动标黄）

用法示例：
  # 1) 仅拉取/刷新 61 位 S2 角色透明原画模板库
  A:\\StarRailAutoChess\\YOLO\\.venv\\Scripts\\python.exe tools/builders/harvest_codex_equipment.py --init-gallery

  # 2) 单次测试当前游戏画面右侧详情框
  A:\\StarRailAutoChess\\YOLO\\.venv\\Scripts\\python.exe tools/builders/harvest_codex_equipment.py --once

  # 3) 被动监听采集模式（打开游戏内「装备图鉴」，手动依次点击装备，按 Ctrl+C 结束导出）
  A:\\StarRailAutoChess\\YOLO\\.venv\\Scripts\\python.exe tools/builders/harvest_codex_equipment.py --watch

  # 4) 仅离线重解析已抓取的右侧详情框截图目录
  A:\\StarRailAutoChess\\YOLO\\.venv\\Scripts\\python.exe tools/builders/harvest_codex_equipment.py --parse-only
"""
from __future__ import annotations

import argparse
import base64
import datetime
import html as html_lib
import json
import logging
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
DEFAULT_RAW_DIR = CAPTURES_DIR / "codex_equipment_raw"
DEFAULT_GALLERY_DIR = CAPTURES_DIR / "codex_gallery"
DEFAULT_OUT_JSON = DATA_DIR / "equipment_codex_official.json"
DEFAULT_OUT_HTML = CAPTURES_DIR / "codex_equipment_review.html"

# 右侧详情框相对游戏客户区的裁剪比例 (x0, y0, x1, y1)
RIGHT_PANEL_ROI: Tuple[float, float, float, float] = (0.715, 0.10, 0.992, 0.965)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CodexEquipmentHarvester")


def _safe_filename(name: str) -> str:
    clean = re.sub(r'[\\/:*?"<>|\s]+', "_", str(name or "").strip()).strip("_")
    return clean or "unnamed"


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def _imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        return False
    path.write_bytes(bytes(buf))
    return True


def _full_bwiki_url(url: str) -> str:
    m = re.match(r"^(https?://[^/]+/images/sr)/thumb/([^/]+/[^/]+/[^/]+)/[^/]+$", url)
    return f"{m.group(1)}/{m.group(2)}" if m else url


def ensure_character_gallery(
    gallery_dir: Path = DEFAULT_GALLERY_DIR,
    force: bool = False,
) -> Path:
    """确保 61 位 S2 角色官方透明原画 PNG 已本地缓存。"""
    chars_dir = gallery_dir / "characters_rgba"
    chars_dir.mkdir(parents=True, exist_ok=True)

    bw_file = DATA_DIR / "bwiki_characters_s2.json"
    if not bw_file.exists():
        logger.warning("未找到角色清单文件: %s", bw_file)
        return chars_dir

    bw_chars = json.loads(bw_file.read_text(encoding="utf-8"))

    def _dl_char(entry: Dict[str, Any]) -> Tuple[str, bool]:
        name = str(entry.get("name") or "").strip()
        url = str(entry.get("icon") or "").strip()
        if not name or not url:
            return (name, False)
        dst = chars_dir / f"{_safe_filename(name)}.png"
        if not force and dst.exists() and dst.stat().st_size > 500:
            return (name, True)
        for cand in (_full_bwiki_url(url), url):
            try:
                req = urllib.request.Request(
                    cand,
                    headers={"User-Agent": "Mozilla/5.0", "Referer": "https://wiki.biligame.com/"},
                )
                raw = urllib.request.urlopen(req, timeout=12).read()
                arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if arr is not None and arr.size > 0:
                    dst.write_bytes(raw)
                    return (name, True)
            except Exception:
                continue
        return (name, False)

    need_chars = [
        e
        for e in bw_chars
        if force or not (chars_dir / f"{_safe_filename(str(e.get('name') or ''))}.png").exists()
    ]
    if need_chars:
        logger.info("正在拉取 %d 位 S2 角色官方透明原画至 %s ...", len(need_chars), chars_dir)
        with ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(_dl_char, need_chars))
        ok_cnt = sum(1 for _, ok in res if ok)
        logger.info("角色原画拉取完成: %d/%d 成功", ok_cnt, len(need_chars))

    return chars_dir


class AlphaMaskedMatcher:
    """向量化 Alpha 前景掩码 NCC + 低置信 GPU DINOv2 语义兜底混合匹配器。"""

    def __init__(self, template_size: int = 64, circle_ratio: float = 0.42) -> None:
        self.template_size = int(template_size)
        self.circle_ratio = float(circle_ratio)
        # (name, fg_bool_64, unit_vec_float32)
        self.templates: List[Tuple[str, np.ndarray, np.ndarray]] = []
        self._comp_imgs: List[Tuple[str, np.ndarray]] = []
        self._dino_engine: Optional[Any] = None
        self._dino_names: List[str] = []
        self._dino_feats: Optional[np.ndarray] = None

    def add_template_array(self, name: str, arr: np.ndarray) -> bool:
        if arr is None or arr.size == 0:
            return False
        t_sz = self.template_size
        resized = cv2.resize(arr, (t_sz, t_sz), interpolation=cv2.INTER_AREA)
        if resized.ndim == 3 and resized.shape[2] == 4:
            bgr = resized[:, :, :3].astype(np.float32)
            alpha = resized[:, :, 3]
            a_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
            comp = (bgr * a_f + 56.0 * (1.0 - a_f)).astype(np.uint8)
        else:
            bgr = (
                resized[:, :, :3] if resized.ndim == 3 else cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            ).astype(np.float32)
            alpha = np.full((t_sz, t_sz), 255, dtype=np.uint8)
            comp = bgr.astype(np.uint8)

        yy, xx = np.ogrid[:t_sz, :t_sz]
        base_mask = (
            (xx - (t_sz - 1) / 2.0) ** 2 + (yy - (t_sz - 1) / 2.0) ** 2
        ) <= (t_sz * self.circle_ratio) ** 2
        fg = (alpha > 170) & base_mask
        if int(fg.sum()) < 50:
            fg = base_mask

        pix = bgr[fg]
        pix_z = pix - pix.mean(axis=0, keepdims=True)
        norm = float(np.linalg.norm(pix_z))
        if norm < 1e-6:
            return False

        self.templates = [t for t in self.templates if t[0] != name]
        self.templates.append((name, fg, pix_z / norm))
        self._comp_imgs = [c for c in self._comp_imgs if c[0] != name]
        self._comp_imgs.append((name, comp))
        self._dino_feats = None
        return True

    def load_directory(self, folder: Path, name_map: Optional[Dict[str, str]] = None) -> int:
        if not folder.exists():
            return 0
        loaded = 0
        for p in sorted(folder.glob("*.png")):
            stem = p.stem
            canon = (name_map or {}).get(stem, stem)
            arr = _imread_unicode(p)
            if arr is not None and self.add_template_array(canon, arr):
                loaded += 1
        return loaded

    def _ensure_dino(self) -> bool:
        if self._dino_feats is not None:
            return True
        if not self._comp_imgs:
            return False
        try:
            from deep_metric.metric_engine import DeepMetricEngine

            if self._dino_engine is None:
                self._dino_engine = DeepMetricEngine()
            self._dino_names = [n for n, _ in self._comp_imgs]
            imgs = [im for _, im in self._comp_imgs]
            self._dino_feats = self._dino_engine.extract_features_batch(imgs)
            return True
        except Exception as exc:
            logger.warning("DINOv2 语义兜底不可用，仅使用 Alpha-NCC: %s", exc)
            return False

    def match(
        self,
        crop_bgr: np.ndarray,
        trims: Sequence[float] = (0.03, 0.06, 0.09),
        shifts: Sequence[int] = (-2, 0, 2),
        top_k: int = 3,
        dino_fallback_thresh: float = 0.74,
    ) -> List[Tuple[str, float]]:
        if crop_bgr is None or crop_bgr.size == 0 or not self.templates:
            return []
        if crop_bgr.ndim == 2:
            crop_bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
        elif crop_bgr.shape[2] == 4:
            crop_bgr = crop_bgr[:, :, :3]

        t_sz = self.template_size
        ch, cw = crop_bgr.shape[:2]
        best_ncc: Dict[str, float] = {}

        for trim in trims:
            ty, tx = int(round(ch * trim)), int(round(cw * trim))
            sub = (
                crop_bgr[ty : ch - ty, tx : cw - tx]
                if (ch - 2 * ty > 8 and cw - 2 * tx > 8)
                else crop_bgr
            )
            q = cv2.resize(sub, (t_sz, t_sz), interpolation=cv2.INTER_AREA).astype(np.float32)
            for dy in shifts:
                for dx in shifts:
                    if dx == 0 and dy == 0:
                        shifted = q
                    else:
                        M = np.float32([[1, 0, dx], [0, 1, dy]])
                        shifted = cv2.warpAffine(q, M, (t_sz, t_sz), borderMode=cv2.BORDER_REPLICATE)
                    for name, fg, t_unit in self.templates:
                        qp = shifted[fg]
                        qp_z = qp - qp.mean(axis=0, keepdims=True)
                        qn = float(np.linalg.norm(qp_z))
                        if qn < 1e-6:
                            continue
                        sc = float(np.sum((qp_z / qn) * t_unit))
                        if sc > best_ncc.get(name, -1.0):
                            best_ncc[name] = sc

        ranked = sorted(best_ncc.items(), key=lambda x: -x[1])
        if ranked and ranked[0][1] >= dino_fallback_thresh:
            return [(n, round(s, 4)) for n, s in ranked[:top_k]]

        # 低 NCC 时（如轻微缩放偏移或不同角度立绘），融合 DINOv2-Small 语义特征做稳健兜底
        if self._ensure_dino() and self._dino_engine is not None and self._dino_feats is not None:
            m_y, m_x = int(round(ch * 0.14)), int(round(cw * 0.14))
            q_inner = crop_bgr[m_y : ch - m_y, m_x : cw - m_x] if (ch - 2 * m_y > 8 and cw - 2 * m_x > 8) else crop_bgr
            qf = self._dino_engine.extract_feature(q_inner)
            dino_sims = np.dot(self._dino_feats, qf)
            fused: Dict[str, float] = {}
            for idx, name in enumerate(self._dino_names):
                ncc_val = max(0.0, best_ncc.get(name, 0.0))
                dino_val = max(0.0, float(dino_sims[idx]))
                fused[name] = 0.55 * ncc_val + 0.45 * dino_val
            ranked_fused = sorted(fused.items(), key=lambda x: -x[1])
            return [(n, round(s, 4)) for n, s in ranked_fused[:top_k]]

        return [(n, round(s, 4)) for n, s in ranked[:top_k]]


def crop_right_panel(frame: np.ndarray, roi: Tuple[float, float, float, float] = RIGHT_PANEL_ROI) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, int(round(w * roi[0])))
    y0 = max(0, int(round(h * roi[1])))
    x1 = min(w, int(round(w * roi[2])))
    y1 = min(h, int(round(h * roi[3])))
    return frame[y0:y1, x0:x1].copy()


def _tight_title_crop(panel: np.ndarray) -> np.ndarray:
    """裁剪右侧详情框顶部装备名【紧凑单行框】：按亮色文字像素自动裁掉右侧空白，消除 Det-skip 尾标点噪点。"""
    ph, pw = panel.shape[:2]
    x0, x1 = int(round(pw * 0.255)), int(round(pw * 0.95))
    y0, y1 = int(round(ph * 0.036)), int(round(ph * 0.084))
    band = panel[y0:y1, x0:x1]
    if band.size == 0:
        return band
    # 标题文字为高亮白字，背景为深紫蓝，按亮度投影收紧左右边界
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    bright_cols = np.where(gray.max(axis=0) > 150)[0]
    if bright_cols.size >= 8:
        pad = max(6, int(round(band.shape[0] * 0.22)))
        cx0 = max(0, int(bright_cols[0]) - pad)
        cx1 = min(band.shape[1], int(bright_cols[-1]) + pad)
        return band[:, cx0:cx1]
    return band


def _crop_title_strip(panel: np.ndarray) -> np.ndarray:
    """裁剪右侧详情框顶部的装备名称宽条（Det-skip 兜底时使用）。"""
    ph, pw = panel.shape[:2]
    y0, y1 = int(round(ph * 0.02)), int(round(ph * 0.115))
    x0, x1 = int(round(pw * 0.22)), int(round(pw * 0.96))
    return panel[y0:y1, x0:x1]


def _normalize_ocr_lines(dets: Sequence[Dict[str, Any]], offset_x: int = 0, offset_y: int = 0) -> List[Dict[str, Any]]:
    lines: List[Dict[str, Any]] = []
    for d in dets or ():
        txt = str(d.get("text") or "").strip()
        bx = d.get("box") or d.get("bbox")
        if not txt or not bx or len(bx) < 4:
            continue
        lines.append(
            {
                "text": txt,
                "conf": round(float(d.get("conf", d.get("score", 0.0))), 4),
                "box": [
                    int(bx[0]) + offset_x,
                    int(bx[1]) + offset_y,
                    int(bx[2]) + offset_x,
                    int(bx[3]) + offset_y,
                ],
            }
        )
    lines.sort(key=lambda r: (r["box"][1], r["box"][0]))
    return lines


def _detect_avatar_circles_in_band(
    panel: np.ndarray,
    band_y0: int,
    band_y1: int,
) -> List[Tuple[int, int, int, int]]:
    """精准检测「适配角色」区域内的圆形头像框（结合严格圆径约束与 HoughCircles，防止与斜向背景光带粘连）。"""
    ph, pw = panel.shape[:2]
    y0 = max(0, min(ph - 1, band_y0))
    y1 = max(y0, min(ph, band_y1))
    if y1 - y0 < 16:
        return []

    # 图鉴内圆形头像直径稳定在面板宽度的 ~9.3% (范围 7.5% ~ 12.2%)
    min_d = max(14, int(round(pw * 0.075)))
    max_d = max(min_d + 4, int(round(pw * 0.125)))
    exp_r = pw * 0.047

    band = panel[y0:y1, :]
    bh = band.shape[0]
    strip = max(2, min(6, bh // 6))
    bg_samples = np.vstack([band[:strip, :].reshape(-1, 3), band[-strip:, :].reshape(-1, 3)])
    bg_med = np.median(bg_samples, axis=0)
    diff = np.linalg.norm(band.astype(np.float32) - bg_med.astype(np.float32), axis=2)

    # 先用稍高阈值避开浅蓝背景斜光带，并抹除紧贴顶部的横向分隔细线
    diff_clean = diff.copy()
    row_bright_frac = (diff_clean > 18.0).mean(axis=1)
    # 若某横行超过 55% 宽度与背景有色差，判定为水平分隔线，将其清零防止与下方圆形头像桥接
    divider_rows = np.where(row_bright_frac > 0.55)[0]
    for dr in divider_rows:
        r0 = max(0, int(dr) - 2)
        r1 = min(bh, int(dr) + 3)
        diff_clean[r0:r1, :] = 0.0

    boxes: List[Tuple[int, int, int, int]] = []
    for thresh in (30.0, 24.0):
        mask = (diff_clean > thresh).astype(np.uint8) * 255
        k = max(3, int(round(pw * 0.007)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cand: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if min_d <= w <= max_d and min_d <= h <= max_d and 0.85 <= (w / max(1, h)) <= 1.18:
                cand.append((x, y0 + y, x + w, y0 + y + h))
        if len(cand) >= len(boxes):
            boxes = cand

    # 补充 HoughCircles 找回任何被背景亮条桥接导致轮廓过大的漏检圆
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(14, int(round(pw * 0.095))),
        param1=75,
        param2=24,
        minRadius=max(7, int(round(exp_r * 0.80))),
        maxRadius=max(10, int(round(exp_r * 1.18))),
    )
    if circles is not None:
        for cx, cy, cr in np.round(circles[0]).astype(int):
            bx0 = max(0, int(cx - cr))
            by0 = max(0, int(cy - cr))
            bx1 = min(pw, int(cx + cr))
            by1 = min(bh, int(cy + cr))
            if (bx1 - bx0) < min_d or (by1 - by0) < min_d:
                continue
            # 验证圆内确实有前景内容（与背景色差显著）
            roi_diff = float(np.mean(diff[by0:by1, bx0:bx1]))
            if roi_diff < 22.0:
                continue
            abs_box = (bx0, y0 + by0, bx1, y0 + by1)
            # 若与已有轮廓框中心距离 > 0.65 * exp_d，则补入
            duplicate = False
            for eb in boxes:
                ecx = 0.5 * (eb[0] + eb[2])
                ecy = 0.5 * (eb[1] + eb[3])
                if abs(cx - ecx) < exp_r * 1.3 and abs((y0 + cy) - ecy) < exp_r * 1.3:
                    duplicate = True
                    break
            if not duplicate:
                boxes.append(abs_box)

    if boxes:
        avg_h = max(12.0, float(np.median([b[3] - b[1] for b in boxes])))
        boxes.sort(key=lambda b: (int(round((b[1] + b[3]) * 0.5 / (avg_h * 0.8))), b[0]))
    return boxes


def _extract_header_icon(panel: np.ndarray) -> Optional[np.ndarray]:
    """裁剪详情面板左上角的装备图标。"""
    ph, pw = panel.shape[:2]
    x0, x1 = int(round(pw * 0.038)), int(round(pw * 0.245))
    side = max(16, x1 - x0)
    y0 = int(round(ph * 0.034))
    y1 = min(ph, y0 + side)
    if y1 > y0 and x1 > x0:
        return panel[y0:y1, x0:x1].copy()
    return None


def _load_known_equipment_names() -> List[str]:
    names: List[str] = []
    seen = set()
    for fname in ("sr_wiki_equipment_8195.json", "equipment.json"):
        p = DATA_DIR / fname
        if not p.exists():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            items = raw.get("equipment", []) if isinstance(raw, dict) else raw
            for it in items:
                if isinstance(it, dict) and it.get("name"):
                    n = str(it["name"]).strip()
                    if n and n not in seen:
                        seen.add(n)
                        names.append(n)
        except Exception:
            continue
    return names


class CodexEquipmentParser:
    """装备图鉴右侧详情框精简解析器（仅提取：装备图标、装备名、推荐角色）。"""

    def __init__(self, gallery_dir: Path = DEFAULT_GALLERY_DIR) -> None:
        from rapid_ocr.ocr_engine import RapidOCREngine

        self.gallery_dir = gallery_dir
        self.ocr = RapidOCREngine()
        self.known_equipment_names = _load_known_equipment_names()

        chars_dir = ensure_character_gallery(gallery_dir, force=False)
        # 规范角色名映射：与 data/characters.json 主名称完全对齐
        canon_char_alias = {
            "开拓者·欢愉": "开拓者",
            "三月七·巡猎": "三月七",
        }
        char_name_map: Dict[str, str] = {}
        bw_file = DATA_DIR / "bwiki_characters_s2.json"
        if bw_file.exists():
            for entry in json.loads(bw_file.read_text(encoding="utf-8")):
                nm = str(entry.get("name") or "").strip()
                if nm:
                    canon_nm = canon_char_alias.get(nm, nm)
                    char_name_map[_safe_filename(nm)] = canon_nm
                    char_name_map[_safe_filename(canon_nm)] = canon_nm

        self.char_matcher = AlphaMaskedMatcher(template_size=64, circle_ratio=0.42)
        n_chars = self.char_matcher.load_directory(chars_dir, name_map=char_name_map)
        logger.info("图鉴解析器就绪: 角色透明模板=%d", n_chars)

    def _fuzzy_fix_equipment_name(self, raw_title: str) -> str:
        clean = re.sub(r"[：:，,。\.!\?\s]+$", "", str(raw_title or "").strip()).rstrip("·•-")
        # 规范化 OCR 常见分隔符误读（如 "武器大师-特权" / "随便骰子•特权" -> "武器大师·特权"）
        clean = re.sub(r"[-•・—]+(?=特权)", "·", clean)
        if not clean or clean in self.known_equipment_names:
            return clean
        # 精确子串唯一补全（如 "金垃圾袋" -> "黄金垃圾袋"）
        if len(clean) >= 3:
            sub_hits = [
                cand
                for cand in self.known_equipment_names
                if clean in cand and abs(len(cand) - len(clean)) == 1 and ("·" in cand) == ("·" in clean)
            ]
            if len(sub_hits) == 1:
                return sub_hits[0]
        best_name = clean
        best_ratio = 0.0
        s1 = set(clean)
        for cand in self.known_equipment_names:
            if ("·" in cand) != ("·" in clean):
                continue
            if abs(len(cand) - len(clean)) > 1:
                continue
            inter = len(s1 & set(cand))
            ratio = (2.0 * inter) / max(1, len(clean) + len(cand))
            if ratio > best_ratio:
                best_ratio = ratio
                best_name = cand
        return best_name if best_ratio >= 0.78 else clean

    def extract_title_fast(self, panel_bgr: np.ndarray) -> Tuple[str, str, float]:
        """优先走 RapidOCR Det-skip 紧裁剪单行极速识别（~15ms，禁用 pHash 防短词碰撞），失败再回退检测。"""
        t0 = time.perf_counter()
        tight = _tight_title_crop(panel_bgr)
        raw_fast, conf_fast = self.ocr.recognize_roi(
            tight,
            box=None,
            skip_detection=True,
            use_cache=False,
        )
        raw_fast = re.sub(r"[：:，,。\.!\?\s]+$", "", str(raw_fast or "").strip()).rstrip("·•")
        if raw_fast and len(raw_fast) >= 2 and float(conf_fast) >= 0.75:
            title = self._fuzzy_fix_equipment_name(raw_fast)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return title, raw_fast, dt_ms

        # 兜底：若不同分辨率导致单行框偏移，回退到顶部标题条检测
        strip = _crop_title_strip(panel_bgr)
        if strip is None or strip.size == 0:
            return "", "", (time.perf_counter() - t0) * 1000.0
        sh, sw = strip.shape[:2]
        if sh > 96:
            scale = 96.0 / float(sh)
            strip = cv2.resize(strip, (max(16, int(round(sw * scale))), 96), interpolation=cv2.INTER_AREA)
        dets, _ocr_ms = self.ocr.detect_and_recognize(strip)
        lines = _normalize_ocr_lines(dets)
        if not lines:
            return "", "", (time.perf_counter() - t0) * 1000.0
        raw_title = lines[0]["text"]
        if len(raw_title) < 2 and len(lines) > 1:
            raw_title = lines[1]["text"]
        title = self._fuzzy_fix_equipment_name(raw_title)
        return title, raw_title, (time.perf_counter() - t0) * 1000.0

    def parse_panel(
        self,
        panel_bgr: np.ndarray,
        source_file: str = "",
        crop_out_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        ph, pw = panel_bgr.shape[:2]

        # 1. 装备名（仅 OCR 顶部标题条，避免整板 OCR 浪费时间）
        title, raw_title, title_ms = self.extract_title_fast(panel_bgr)

        # 2. 装备图标（左上角）
        header_icon = _extract_header_icon(panel_bgr)
        icon_rel_path = ""
        if header_icon is not None and crop_out_dir is not None and title:
            icon_file = crop_out_dir / "icons" / f"{_safe_filename(title)}.png"
            if _imwrite_unicode(icon_file, header_icon):
                icon_rel_path = str(icon_file.relative_to(CAPTURES_DIR)).replace("\\", "/")

        # 3. 仅对下半区左栏执行轻量 OCR，快速定位「适配角色」及其下方分节线（跳过大段描述文本）
        sec_y0, sec_y1 = int(round(ph * 0.45)), int(round(ph * 0.98))
        sec_x0, sec_x1 = 0, int(round(pw * 0.45))
        sec_roi = panel_bgr[sec_y0:sec_y1, sec_x0:sec_x1]
        # 缩放至 320px 高以大幅提速（仍保持中文清晰，坐标按比例还原）
        sh, sw = sec_roi.shape[:2]
        sec_scale = 320.0 / float(sh) if sh > 320 else 1.0
        sec_small = (
            cv2.resize(sec_roi, (max(16, int(round(sw * sec_scale))), 320), interpolation=cv2.INTER_AREA)
            if sec_scale < 1.0
            else sec_roi
        )
        sec_dets, sec_ms = self.ocr.detect_and_recognize(sec_small)
        sec_lines = _normalize_ocr_lines(sec_dets)
        if sec_scale < 1.0:
            inv = 1.0 / sec_scale
            for ln in sec_lines:
                ln["box"] = [
                    int(round(ln["box"][0] * inv)) + sec_x0,
                    int(round(ln["box"][1] * inv)) + sec_y0,
                    int(round(ln["box"][2] * inv)) + sec_x0,
                    int(round(ln["box"][3] * inv)) + sec_y0,
                ]
        else:
            for ln in sec_lines:
                ln["box"] = [
                    ln["box"][0] + sec_x0,
                    ln["box"][1] + sec_y0,
                    ln["box"][2] + sec_x0,
                    ln["box"][3] + sec_y0,
                ]
        ocr_ms = title_ms + float(sec_ms)

        char_anchor: Optional[Dict[str, Any]] = None
        next_section_y1: Optional[int] = None
        for ln in sec_lines:
            t = ln["text"]
            if "适配角色" in t and char_anchor is None:
                char_anchor = ln
            elif char_anchor is not None and ln["box"][1] > char_anchor["box"][3] + ph * 0.04:
                if next_section_y1 is None:
                    next_section_y1 = ln["box"][1]

        rec_chars: List[str] = []
        rec_chars_detail: List[Dict[str, Any]] = []
        if char_anchor is not None:
            band_y0 = int(char_anchor["box"][3] + ph * 0.006)
            band_y1 = (
                int(next_section_y1 - ph * 0.008)
                if next_section_y1 is not None
                else int(min(ph, char_anchor["box"][3] + ph * 0.28))
            )
            av_boxes = _detect_avatar_circles_in_band(
                panel_bgr,
                band_y0=band_y0,
                band_y1=band_y1,
            )
            for idx, bx in enumerate(av_boxes):
                crop = panel_bgr[bx[1] : bx[3], bx[0] : bx[2]]
                matches = self.char_matcher.match(crop, top_k=3)
                top1_name, top1_score = matches[0] if matches else ("UNKNOWN", 0.0)
                top2_name, top2_score = matches[1] if len(matches) > 1 else ("", 0.0)
                margin = round(top1_score - top2_score, 4)
                low_conf = (top1_score < 0.72) or (margin < 0.08)

                crop_rel = ""
                if crop_out_dir is not None and title:
                    cf = crop_out_dir / "avatars" / f"{_safe_filename(title)}_{idx:02d}_{_safe_filename(top1_name)}.png"
                    if _imwrite_unicode(cf, crop):
                        crop_rel = str(cf.relative_to(CAPTURES_DIR)).replace("\\", "/")

                if top1_name != "UNKNOWN":
                    rec_chars.append(top1_name)
                rec_chars_detail.append(
                    {
                        "index": idx,
                        "name": top1_name,
                        "score": top1_score,
                        "margin": margin,
                        "top2": [top2_name, top2_score],
                        "low_confidence": low_conf,
                        "crop": crop_rel,
                    }
                )

        return {
            "name": title,
            "raw_title": raw_title,
            "icon_crop": icon_rel_path,
            "recommended_characters": rec_chars,
            "recommended_characters_detail": rec_chars_detail,
            "source_file": source_file,
            "ocr_ms": round(float(ocr_ms), 1),
        }


def build_codex_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    gallery_dir: Path = DEFAULT_GALLERY_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    out_html: Path = DEFAULT_OUT_HTML,
) -> Dict[str, Any]:
    """离线解析已采集的右侧详情框截图，生成精简结构化 JSON（仅图标/装备名/推荐角色）与 HTML 校对页。"""
    parser = CodexEquipmentParser(gallery_dir=gallery_dir)
    pngs = sorted(p for p in raw_dir.glob("*.png") if p.is_file())
    if not pngs:
        logger.warning("目录中暂无待解析的详情框截图: %s", raw_dir)
        return {"total_count": 0, "items": {}, "by_character": {}}

    logger.info("正在解析 %d 张右侧详情框截图...", len(pngs))
    items_by_name: Dict[str, Dict[str, Any]] = {}
    for p in pngs:
        img = _imread_unicode(p)
        if img is None:
            continue
        bgr = img[:, :, :3] if (img.ndim == 3 and img.shape[2] == 4) else img
        rec = parser.parse_panel(bgr, source_file=p.name, crop_out_dir=raw_dir)
        key = parser._fuzzy_fix_equipment_name(rec["name"] or p.stem)
        rec["name"] = key
        prev = items_by_name.get(key)
        if prev is None or len(rec["recommended_characters"]) >= len(prev["recommended_characters"]):
            items_by_name[key] = rec

    # 反向索引：角色名 -> 官方推荐装备名列表
    by_character: Dict[str, List[str]] = {}
    for eq_name, rec in sorted(items_by_name.items()):
        for ch in rec.get("recommended_characters", []):
            lst = by_character.setdefault(ch, [])
            if eq_name not in lst:
                lst.append(eq_name)

    low_conf_items = [
        eq_name
        for eq_name, rec in items_by_name.items()
        if any(c.get("low_confidence") for c in rec.get("recommended_characters_detail", []))
    ]

    dataset = {
        "schema_version": "1.1",
        "source": "in_game_equipment_codex_visual_capture",
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_count": len(items_by_name),
        "low_confidence_count": len(low_conf_items),
        "low_confidence_items": low_conf_items,
        "items": items_by_name,
        "by_character": dict(sorted(by_character.items())),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "已导出结构化图鉴 JSON: %s (共 %d 件装备, 低置信度 %d 件)",
        out_json,
        len(items_by_name),
        len(low_conf_items),
    )

    _export_review_html(dataset, out_html=out_html)
    logger.info("已生成可视化校对页: %s", out_html)
    return dataset


def _img_to_data_uri(path: Path, max_w: int = 128) -> str:
    if not path.exists():
        return ""
    img = _imread_unicode(path)
    if img is None:
        return ""
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    h, w = img.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        img = cv2.resize(img, (max_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    b64 = base64.b64encode(bytes(buf)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _export_review_html(dataset: Dict[str, Any], out_html: Path) -> None:
    rows_html: List[str] = []
    for eq_name, rec in sorted(dataset.get("items", {}).items()):
        icon_uri = _img_to_data_uri(CAPTURES_DIR / rec["icon_crop"], max_w=72) if rec.get("icon_crop") else ""
        av_chips: List[str] = []
        for av in rec.get("recommended_characters_detail", []):
            uri = _img_to_data_uri(CAPTURES_DIR / av["crop"], max_w=48) if av.get("crop") else ""
            cls = "chip warn" if av.get("low_confidence") else "chip ok"
            tip = f"score={av['score']} margin={av['margin']} top2={av['top2']}"
            av_chips.append(
                f'<span class="{cls}" title="{html_lib.escape(tip)}">'
                + (f'<img src="{uri}" />' if uri else "")
                + f'{html_lib.escape(av["name"])} <small>{av["score"]:.2f}</small></span>'
            )

        rows_html.append(
            f"""
            <tr>
              <td>{f'<img class="eq-icon" src="{icon_uri}"/>' if icon_uri else '<span class="muted">无</span>'}</td>
              <td><b>{html_lib.escape(eq_name)}</b></td>
              <td>{''.join(av_chips) or '<span class="muted">无推荐角色</span>'}</td>
            </tr>
            """
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>装备图鉴采集校对报告 ({dataset['total_count']} 件)</title>
<style>
  body {{ font-family: "Microsoft YaHei", sans-serif; background: #161829; color: #e8ecf8; margin: 24px; }}
  h1 {{ margin: 0 0 8px; font-size: 20px; }}
  .summary {{ color: #9aa6c9; margin-bottom: 16px; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e2138; border-radius: 8px; overflow: hidden; }}
  th, td {{ border-bottom: 1px solid #2e3354; padding: 10px 14px; text-align: left; vertical-align: middle; font-size: 13px; }}
  th {{ background: #262b47; color: #c7d2f0; }}
  .eq-icon {{ width: 52px; height: 52px; border-radius: 6px; object-fit: contain; background: #121423; }}
  .chip {{ display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; margin: 2px; border-radius: 16px; font-size: 12px; }}
  .chip img {{ width: 24px; height: 24px; border-radius: 50%; object-fit: cover; }}
  .chip.ok {{ background: #25383c; border: 1px solid #3c7d6e; }}
  .chip.warn {{ background: #4a3520; border: 1px solid #d49635; color: #ffd98a; }}
  .muted {{ color: #6e7799; }}
</style>
</head>
<body>
  <h1>装备图鉴采集校对报告（图标 / 装备名 / 推荐角色）</h1>
  <div class="summary">已采集装备: <b>{dataset['total_count']}</b> 件 ｜ 需重点复核（低置信度）: <b>{dataset['low_confidence_count']}</b> 件 ｜ 覆盖适配角色: <b>{len(dataset.get('by_character', {}))}</b> 位 ｜ 更新时间: {html_lib.escape(dataset['updated_at'])}</div>
  <table>
    <thead><tr><th style="width:72px">装备图标</th><th style="width:180px">装备名</th><th>官方推荐角色</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")


def _capture_live_frame() -> Optional[np.ndarray]:
    from core.infra.capture import get_shared_capture

    cap = get_shared_capture()
    frame = cap.capture_single_frame() if hasattr(cap, "capture_single_frame") else None
    if frame is None:
        started = False
        if not getattr(cap, "is_running", False):
            cap.start()
            started = True
        try:
            frame = cap.get_latest_frame(timeout=2.0)
        finally:
            if started:
                cap.stop()
    return frame


def run_once(raw_dir: Path, gallery_dir: Path, out_json: Path, out_html: Path) -> int:
    frame = _capture_live_frame()
    if frame is None:
        logger.error("未能捕获到《崩坏：星穹铁道》窗口，请确认游戏已打开且未最小化。")
        return 1
    panel = crop_right_panel(frame)
    parser = CodexEquipmentParser(gallery_dir=gallery_dir)
    rec = parser.parse_panel(panel, source_file="live_once", crop_out_dir=raw_dir)

    title = rec["name"] or f"panel_{datetime.datetime.now().strftime('%H%M%S')}"
    saved_path = raw_dir / f"{_safe_filename(title)}.png"
    _imwrite_unicode(saved_path, panel)
    logger.info("已保存右侧详情框截图: %s", saved_path)
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    build_codex_dataset(raw_dir=raw_dir, gallery_dir=gallery_dir, out_json=out_json, out_html=out_html)
    return 0


def run_watch(
    raw_dir: Path,
    gallery_dir: Path,
    out_json: Path,
    out_html: Path,
    poll_interval_s: float = 0.12,
    overwrite: bool = False,
) -> int:
    """被动监听模式：直接以顶部标题条快速 OCR 判重，新装备零延迟落盘，Ctrl+C 后统一离线解析。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    parser = CodexEquipmentParser(gallery_dir=gallery_dir)

    # 启动时预加载已采集的装备名，支持断点续采、秒级跳过重复项
    captured_names: set[str] = set()
    if not overwrite:
        for existing in raw_dir.glob("*.png"):
            if existing.is_file():
                captured_names.add(existing.stem)
        if out_json.exists():
            try:
                prev_data = json.loads(out_json.read_text(encoding="utf-8"))
                for eq_name in (prev_data.get("items") or {}).keys():
                    captured_names.add(str(eq_name))
                    captured_names.add(_safe_filename(str(eq_name)))
            except Exception:
                pass

    logger.info("=" * 68)
    logger.info("已启动【OCR 快速判重被动监听模式】（仅采集右侧详情框，已预加载 %d 件历史装备）", len(captured_names))
    logger.info("请在游戏内「装备图鉴」快速逐个点击装备；采集完成后按 Ctrl+C 自动批量解析导出。")
    logger.info("=" * 68)

    pending_title: str = ""
    pending_hits: int = 0
    new_count: int = 0

    try:
        while True:
            frame = _capture_live_frame()
            if frame is None:
                time.sleep(max(0.4, poll_interval_s))
                continue
            panel = crop_right_panel(frame)
            title, _raw, title_ms = parser.extract_title_fast(panel)

            if not title:
                pending_title = ""
                pending_hits = 0
                time.sleep(poll_interval_s)
                continue

            safe_title = _safe_filename(title)
            if title in captured_names or safe_title in captured_names:
                pending_title = ""
                pending_hits = 0
                time.sleep(poll_interval_s)
                continue

            # 连续 2 帧标题一致即确认画面已切稳（防切换动画拖影），直接落盘不阻塞点击节奏
            if title == pending_title:
                pending_hits += 1
            else:
                pending_title = title
                pending_hits = 1

            if pending_hits >= 2:
                dst = raw_dir / f"{safe_title}.png"
                _imwrite_unicode(dst, panel)
                captured_names.add(title)
                captured_names.add(safe_title)
                new_count += 1
                pending_title = ""
                pending_hits = 0
                logger.info(
                    "[+%03d | 总%03d] 已抓取: %s (标题OCR %.0fms)",
                    new_count,
                    len([p for p in raw_dir.glob("*.png") if p.is_file()]),
                    title,
                    title_ms,
                )

            time.sleep(poll_interval_s)
    except KeyboardInterrupt:
        logger.info("\n收到 Ctrl+C（本次新抓取 %d 件），正在离线批量解析并导出 JSON + HTML 校对页...", new_count)

    build_codex_dataset(raw_dir=raw_dir, gallery_dir=gallery_dir, out_json=out_json, out_html=out_html)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="合规装备图鉴右侧详情框采集器（仅提取图标/装备名/推荐角色）")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--init-gallery", action="store_true", help="仅拉取/刷新 61 位 S2 角色透明原画模板库")
    mode.add_argument("--once", action="store_true", help="单次捕获并解析当前游戏窗口右侧详情框")
    mode.add_argument("--watch", action="store_true", help="被动监听采集模式（默认，按 Ctrl+C 结束导出）")
    mode.add_argument("--parse-only", action="store_true", help="仅离线解析 raw-dir 内已有右侧详情框截图")
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="右侧详情框原始截图目录")
    ap.add_argument("--gallery-dir", type=Path, default=DEFAULT_GALLERY_DIR, help="角色透明模板缓存目录")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON, help="导出结构化 JSON 路径")
    ap.add_argument("--out-html", type=Path, default=DEFAULT_OUT_HTML, help="导出可视化 HTML 校对页路径")
    ap.add_argument("--force-gallery", action="store_true", help="强制重新拉取角色模板")
    ap.add_argument("--overwrite", action="store_true", help="监听模式下不跳过 raw-dir 中已存在的同名装备")
    args = ap.parse_args()

    if args.init_gallery:
        ensure_character_gallery(args.gallery_dir, force=args.force_gallery)
        return 0
    if args.once:
        return run_once(args.raw_dir, args.gallery_dir, args.out_json, args.out_html)
    if args.parse_only:
        build_codex_dataset(args.raw_dir, args.gallery_dir, args.out_json, args.out_html)
        return 0
    return run_watch(args.raw_dir, args.gallery_dir, args.out_json, args.out_html, overwrite=args.overwrite)


if __name__ == "__main__":
    raise SystemExit(main())
