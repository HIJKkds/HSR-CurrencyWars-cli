# -*- coding: utf-8 -*-
"""
tools/harvest_protagonist_halo_codex.py - 游戏内《主角光环图鉴》适配角色自动采集脚本

功能：
1. 复用 core.infra.capture.get_shared_capture() (WGC) 与 ActionExecutor，
   在游戏《主角光环图鉴》界面自动遍历左侧 7 列网格、逐张点击并向下滚动；
2. OCR 识别右侧标题并模糊匹配至 data/protagonist_halo_weights.json 中的 82 条官方主角光环；
3. 自动检测右下角「适配角色」圆形头像（支持单行与多行），使用
   「±2px 抗偏移 Lab 圆形像素相关性 + DINOv2-Small 同尺度语义特征」双路融合匹配
   captures/codex_gallery/characters_rgba/*.png（规范化为当前赛季 characters.json 角色名）；
4. 原子回写 data/protagonist_halo_weights.json 的 `suitable_roles` 字段（保留权重/T度/备注不动），
   并输出可视化验收报告 captures/codex_halo_harvest/report.json & report.html。

用法：
  - 单图离线自检（不点击游戏）:
      python tools/harvest_protagonist_halo_codex.py --image <screenshot.png>
  - 当前游戏画面单页试跑（不点击、不写盘）:
      python tools/harvest_protagonist_halo_codex.py --probe-current
  - 自动遍历图鉴并写回 protagonist_halo_weights.json（请先手动打开游戏内「主角光环图鉴」页面）:
      python tools/harvest_protagonist_halo_codex.py --live --write
  - 随时按 Shift+ESC 或把鼠标甩到屏幕极左上角即可立即紧急熔断。
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import datetime
import difflib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
YOLO_ROOT = PROJECT_ROOT.parent / "YOLO"
for _p in (str(PROJECT_ROOT), str(YOLO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.infra.action import ActionExecutor, ClickMode, EmergencyAbortException, _mouse_input, MOUSEEVENTF_MOVE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_VIRTUALDESK
from core.infra.capture import get_shared_capture
from core.infra.config import get_gallery_dir
from core.infra.elevation import is_admin
from core.infra.geometry import CoordinateTransformer
from deep_metric.metric_engine import DeepMetricEngine
from rapid_ocr.ocr_engine import RapidOCREngine

# 左侧 7 列 × 3 行光环网格（相对于游戏客户区宽高的归一化中心坐标）
GRID_COL_RX = (0.077, 0.168, 0.258, 0.349, 0.439, 0.530, 0.620)
GRID_ROW_RY = (0.285, 0.505, 0.725)
GRID_CARD_W_R = 0.082
GRID_CARD_H_R = 0.205

# 右侧面板区域（归一化）
RIGHT_TITLE_ROI = (0.71, 0.115, 0.965, 0.195)
RIGHT_ADAPT_ROI = (0.705, 0.72, 0.985, 0.965)

_NORM_RE = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）]+")
_MOUSEEVENTF_WHEEL = 0x0800


def _send_mouse_wheel(delta: int) -> None:
    """复用 ActionExecutor 的标准 INPUT 结构体发送 Win32 鼠标滚轮事件（负数向下滚动）。"""
    inp = _mouse_input(0, 0, _MOUSEEVENTF_WHEEL)
    inp.u.mi.mouseData = ctypes.c_uint32(delta & 0xFFFFFFFF).value
    ActionExecutor._send_inputs([inp])


def _norm_title(text: str) -> str:
    return _NORM_RE.sub("", str(text or "").strip()).lower()


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix.lower() or ".png", img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def _load_canonical_season_names() -> Tuple[Set[str], Dict[str, str]]:
    """加载当前赛季有效角色集合，并建立变体名到规范名的映射（如 三月七·巡猎 -> 三月七）。"""
    chars_path = PROJECT_ROOT / "data" / "characters.json"
    valid: Set[str] = set()
    variant_to_canon: Dict[str, str] = {}
    if chars_path.is_file():
        data = json.loads(chars_path.read_text(encoding="utf-8"))
        rows = data.get("characters", data) if isinstance(data, dict) else data
        for row in rows:
            if not isinstance(row, dict) or not row.get("name"):
                continue
            name = str(row["name"]).strip()
            valid.add(name)
            variant_to_canon[name] = name
            for al in row.get("aliases") or ():
                als = str(al or "").strip()
                if als:
                    variant_to_canon[als] = name
    # 处理 codex_gallery 文件名中常见的后缀变体（如 千冶·刃 -> 刃、三月七·巡猎 -> 三月七、知更鸟·晴歌 -> 知更鸟）
    for cname in list(valid):
        variant_to_canon.setdefault(cname, cname)
    return valid, variant_to_canon


def _canonicalize_codex_name(stem: str, valid_names: Set[str], variant_map: Dict[str, str]) -> str:
    s = str(stem or "").strip()
    if s in variant_map:
        return variant_map[s]
    if s in valid_names:
        return s
    # 处理「前缀·角色名」或「角色名·后缀」
    for sep in ("·", "•", "・"):
        if sep in s:
            parts = [p.strip() for p in s.split(sep) if p.strip()]
            for p in parts:
                if p in valid_names:
                    return p
                if p in variant_map:
                    return variant_map[p]
    return s


class CodexCircleAvatarMatcher:
    """面向「适配角色」圆形小头像的高精度双路匹配器（±2px 抗偏移 Lab ZNCC + 同尺度 DINOv2）。"""

    def __init__(self, device: str = "auto") -> None:
        self.valid_names, self.variant_map = _load_canonical_season_names()
        self.size = 64
        yy, xx = np.ogrid[: self.size, : self.size]
        self.circ_mask = ((xx - (self.size - 1) / 2.0) ** 2 + (yy - (self.size - 1) / 2.0) ** 2) <= (
            self.size * 0.43
        ) ** 2
        self.bg_codex = np.array([78, 72, 74], dtype=np.float32)

        dev = device
        if dev == "auto":
            try:
                import torch
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                dev = "cpu"
        bb = "dinov2" if str(dev).startswith("cuda") else "mobilenet_v3"
        self.me = DeepMetricEngine(gallery_dir=str(get_gallery_dir()), device=dev, backbone_type=bb)

        self.ref_names: List[str] = []
        self.ref_labs: List[np.ndarray] = []
        self.ref_dino: Optional[np.ndarray] = None
        self._build_reference_bank()

    def _prep_lab(self, bgr: np.ndarray) -> np.ndarray:
        im = cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)

    def _masked_lab_vec(self, lab_im: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
        if dx != 0 or dy != 0:
            shifted = np.roll(np.roll(lab_im, dy, axis=0), dx, axis=1)
        else:
            shifted = lab_im
        v = shifted[self.circ_mask].reshape(-1)
        v = v - float(v.mean())
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-6 else v

    def _prep_masked_bgr(self, bgr: np.ndarray) -> np.ndarray:
        im = cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        out = np.full((self.size, self.size, 3), self.bg_codex, dtype=np.uint8)
        out[self.circ_mask] = im[self.circ_mask]
        return out

    def _build_reference_bank(self) -> None:
        rgba_dir = PROJECT_ROOT / "captures" / "codex_gallery" / "characters_rgba"
        dino_vecs: List[np.ndarray] = []

        if rgba_dir.is_dir():
            for fp in sorted(rgba_dir.glob("*.png")):
                raw = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if raw is None or raw.size == 0:
                    continue
                if raw.ndim == 3 and raw.shape[2] == 4:
                    a = raw[:, :, 3:4].astype(np.float32) / 255.0
                    comp = (raw[:, :, :3].astype(np.float32) * a + self.bg_codex * (1.0 - a)).astype(np.uint8)
                else:
                    comp = raw[:, :, :3] if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
                canon = _canonicalize_codex_name(fp.stem, self.valid_names, self.variant_map)
                self.ref_names.append(canon)
                self.ref_labs.append(self._prep_lab(comp))
                feat = self.me.extract_feature(self._prep_masked_bgr(comp))
                dino_vecs.append(feat)

        if not self.ref_names:
            raise RuntimeError(f"未找到角色图鉴参考图目录: {rgba_dir}")

        self.ref_pix_vecs = np.stack([self._masked_lab_vec(lab) for lab in self.ref_labs], axis=0)
        self.ref_dino = np.stack(dino_vecs, axis=0)

    def match_circle_crop(self, crop: np.ndarray) -> Tuple[str, float, List[Tuple[str, float]]]:
        """匹配单个圆形头像，返回 (best_name, best_score, top3)。"""
        q_lab = self._prep_lab(crop)
        # 在 ±2px 范围内做抗圆心微偏搜索，取最高 Lab 相关性
        best_pix = np.full(len(self.ref_names), -1.0, dtype=np.float32)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                qv = self._masked_lab_vec(q_lab, dx=dx, dy=dy)
                s = self.ref_pix_vecs @ qv
                best_pix = np.maximum(best_pix, s)

        q_dino = self.me.extract_feature(self._prep_masked_bgr(crop))
        s_dino = self.ref_dino @ q_dino if self.ref_dino is not None else np.zeros_like(best_pix)

        fused = 0.62 * best_pix + 0.38 * s_dino
        # 同规范名多皮肤取最高分
        by_name: Dict[str, float] = {}
        for nm, sc in zip(self.ref_names, fused):
            fsc = float(sc)
            if nm not in by_name or fsc > by_name[nm]:
                by_name[nm] = fsc

        ranked = sorted(by_name.items(), key=lambda kv: -kv[1])
        top3 = [(k, round(v, 4)) for k, v in ranked[:3]]
        return top3[0][0], top3[0][1], top3


def detect_adapt_circles(frame: np.ndarray) -> List[Tuple[int, int, int, np.ndarray]]:
    """在右侧「适配角色」区域检测所有圆形头像，返回 [(abs_cx, abs_cy, r, crop_bgr), ...]。"""
    h, w = frame.shape[:2]
    rx1, ry1, rx2, ry2 = RIGHT_ADAPT_ROI
    ox, oy = int(w * rx1), int(h * ry1)
    roi = frame[oy : int(h * ry2), ox : int(w * rx2)]
    if roi.size == 0:
        return []

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    min_r = max(11, int(round(w * 0.013)))
    max_r = max(20, int(round(w * 0.023)))
    min_dist = max(24, int(round(w * 0.031)))

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=75,
        param2=23,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return []

    raw_cs = [tuple(int(v) for v in c) for c in np.round(circles[0, :]).astype(int)]
    # 过滤掉位于「适配角色」标题行以上的误检圆（头像总在 ROI 下方 y > 18%）
    min_cy = int(roi.shape[0] * 0.20)
    filtered: List[Tuple[int, int, int]] = []
    for cx, cy, r in raw_cs:
        if cy < min_cy:
            continue
        # 校验圆内不是纯暗紫色空白背景（标准差需足够）
        pad = max(6, int(r * 0.7))
        patch = roi[max(0, cy - pad) : cy + pad, max(0, cx - pad) : cx + pad]
        if patch.size == 0 or float(patch.std()) < 16.0:
            continue
        filtered.append((cx, cy, r))

    # 按行（容差 1.5*r）再按 x 升序排序
    row_bucket = max(1, int(min_r * 2.2))
    filtered.sort(key=lambda c: (c[1] // row_bucket, c[0]))

    results: List[Tuple[int, int, int, np.ndarray]] = []
    for cx, cy, r in filtered:
        pad = int(round(r * 1.02))
        x1, y1 = max(0, cx - pad), max(0, cy - pad)
        x2, y2 = min(roi.shape[1], cx + pad), min(roi.shape[0], cy + pad)
        crop = roi[y1:y2, x1:x2]
        if crop.size > 0:
            results.append((ox + cx, oy + cy, r, crop.copy()))
    return results


class HaloCodexHarvester:
    """《主角光环图鉴》自动遍历与适配角色回填引擎"""

    def __init__(self, device: str = "auto", min_sim: float = 0.50) -> None:
        self.min_sim = float(min_sim)
        self.weights_path = PROJECT_ROOT / "data" / "protagonist_halo_weights.json"
        self.weights_data = json.loads(self.weights_path.read_text(encoding="utf-8"))
        self.by_title: Dict[str, Dict[str, Any]] = self.weights_data.get("by_title") or {}
        self.norm_to_title: Dict[str, str] = {_norm_title(t): t for t in self.by_title}

        self.ocr = RapidOCREngine(device="cpu")
        self.matcher = CodexCircleAvatarMatcher(device=device)

    def match_official_halo_title(self, raw_text: str) -> Optional[str]:
        norm = _norm_title(raw_text)
        if not norm:
            return None
        # 1. 严格精确匹配（避免「刷新视界」被「刷新视界·进阶」抢占）
        if norm in self.norm_to_title:
            return self.norm_to_title[norm]
        # 2. 包含匹配：优先选长度最接近的条目，严禁短标题匹配到带后缀的进阶/精英/过载版
        candidates = [
            (abs(len(nk) - len(norm)), title)
            for nk, title in self.norm_to_title.items()
            if len(nk) >= 2 and (nk in norm or norm in nk) and abs(len(nk) - len(norm)) <= 1
        ]
        if candidates:
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]
        # 3. 模糊编辑距离匹配（容忍轻度 OCR 错字）
        close = difflib.get_close_matches(norm, list(self.norm_to_title.keys()), n=1, cutoff=0.78)
        if close:
            return self.norm_to_title[close[0]]
        return None

    def parse_right_panel(self, frame: np.ndarray) -> Dict[str, Any]:
        h, w = frame.shape[:2]
        tx1, ty1, tx2, ty2 = RIGHT_TITLE_ROI
        title_roi = frame[int(h * ty1) : int(h * ty2), int(w * tx1) : int(w * tx2)]
        tdets, _ = self.ocr.detect_and_recognize(title_roi)
        raw_title = " ".join(d["text"] for d in tdets).strip()
        matched_title = self.match_official_halo_title(raw_title)

        circles = detect_adapt_circles(frame)
        roles: List[str] = []
        details: List[Dict[str, Any]] = []
        for idx, (acx, acy, r, crop) in enumerate(circles):
            name, score, top3 = self.matcher.match_circle_crop(crop)
            details.append({
                "index": idx,
                "center": [acx, acy],
                "radius": r,
                "matched_role": name,
                "score": score,
                "top3": top3,
            })
            if score >= self.min_sim and name not in roles:
                roles.append(name)

        return {
            "raw_title": raw_title,
            "matched_title": matched_title,
            "suitable_roles": roles,
            "avatar_details": details,
        }

    def scan_visible_grid_titles(self, frame: np.ndarray) -> List[Tuple[int, int, Optional[str], str]]:
        """批量 OCR 识别左侧 7×3 网格每张卡底部标题，用于跳过已采集卡片提升速度。"""
        h, w = frame.shape[:2]
        boxes: List[List[int]] = []
        centers: List[Tuple[int, int]] = []
        for ry in GRID_ROW_RY:
            for rx in GRID_COL_RX:
                cx, cy = int(w * rx), int(h * ry)
                # 标题位于每张卡下方 30% 区域
                x1 = max(0, int(cx - w * GRID_CARD_W_R * 0.50))
                x2 = min(w, int(cx + w * GRID_CARD_W_R * 0.50))
                y1 = max(0, int(cy + h * GRID_CARD_H_R * 0.22))
                y2 = min(h, int(cy + h * GRID_CARD_H_R * 0.50))
                boxes.append([x1, y1, x2, y2])
                centers.append((cx, cy))

        ocr_res = self.ocr.recognize_rois_bypass_batch(frame, boxes, skip_detection=True, use_cache=False)
        out: List[Tuple[int, int, Optional[str], str]] = []
        for (cx, cy), (txt, _sc) in zip(centers, ocr_res):
            matched = self.match_official_halo_title(txt)
            out.append((cx, cy, matched, txt))
        return out

    def write_suitable_roles(self, harvested: Dict[str, List[str]]) -> int:
        """原子回写 data/protagonist_halo_weights.json 的 suitable_roles 字段（自动 .bak 备份）。"""
        updated = 0
        for title, roles in harvested.items():
            if title in self.by_title:
                self.by_title[title]["suitable_roles"] = list(roles)
                updated += 1

        bak = Path(str(self.weights_path) + ".bak")
        shutil.copy2(self.weights_path, bak)
        tmp = Path(f"{self.weights_path}.tmp_{os.getpid()}")
        tmp.write_text(json.dumps(self.weights_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.weights_path)
        return updated

    def run_live(
        self,
        *,
        write: bool = False,
        max_scrolls: int = 24,
        wheel_steps_per_scroll: int = 4,
        click_delay_s: float = 0.25,
    ) -> Dict[str, Any]:
        """自动遍历游戏内《主角光环图鉴》并采集全部 82 条光环的适配角色。"""
        cap = get_shared_capture()
        if not cap.start():
            raise RuntimeError("未找到《崩坏：星穹铁道》窗口，请确认游戏已打开并停留在「主角光环图鉴」页面。")

        executor = ActionExecutor(dry_run=False, default_mode=ClickMode.PHYSICAL, require_foreground=True)
        hwnd = executor.get_game_hwnd(getattr(cap, "hwnd", None))
        if hwnd:
            try:
                ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                ctypes.windll.user32.SetForegroundWindow(hwnd)
                time.sleep(0.35)
            except Exception:
                pass

        harvested: Dict[str, Dict[str, Any]] = {}
        out_dir = PROJECT_ROOT / "captures" / "codex_halo_harvest"
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "report.json"
        # 断点续传：加载此前已采集的条目
        if report_path.is_file():
            try:
                prev = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(prev.get("items"), dict):
                    harvested.update(prev["items"])
            except Exception:
                pass

        def _flush_progress() -> None:
            rep = {
                "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "harvested_count": len(harvested),
                "total_halos": len(self.by_title),
                "items": harvested,
            }
            report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            if write and harvested:
                self.write_suitable_roles({k: v["suitable_roles"] for k, v in harvested.items()})

        stale_scrolls = 0
        try:
            for scroll_idx in range(max_scrolls + 1):
                frame = cap.capture_single_frame(timeout=2.0)
                if frame is None or frame.size == 0:
                    print("[WARN] 未获取到游戏画面，重试...", flush=True)
                    time.sleep(0.5)
                    continue

                h, w = frame.shape[:2]
                grid_slots = self.scan_visible_grid_titles(frame)
                new_in_page = 0

                for cx, cy, pre_title, raw_lbl in grid_slots:
                    # 若批量 OCR 明确命中已采集光环则跳过，减少无效点击
                    if pre_title and pre_title in harvested:
                        continue
                    # 未解锁卡片通常无标题或显示 ???，直接跳过
                    if raw_lbl and ("?" in raw_lbl or "？" in raw_lbl or "未解锁" in raw_lbl):
                        continue
                    rec = executor.click(
                        cx, cy,
                        hwnd=hwnd,
                        is_capture_coords=True,
                        cap_w=w,
                        cap_h=h,
                        min_delay_ms=45,
                        max_delay_ms=75,
                    )
                    if rec.get("skipped"):
                        print(f"[WARN] 点击被跳过 ({rec.get('reason')})，请将焦点切回游戏窗口...", flush=True)
                        time.sleep(1.0)
                        continue
                    time.sleep(click_delay_s)
                    f2 = cap.capture_single_frame(timeout=2.0)
                    if f2 is None or f2.size == 0:
                        continue
                    parsed = self.parse_right_panel(f2)
                    title = parsed["matched_title"] or pre_title
                    if not title:
                        continue
                    if title in harvested:
                        continue
                    harvested[title] = parsed
                    new_in_page += 1
                    print(
                        f"[{len(harvested):02d}/{len(self.by_title)}] {title} -> 适配角色={parsed['suitable_roles']}",
                        flush=True,
                    )
                    _flush_progress()

                if len(harvested) >= len(self.by_title):
                    print("[DONE] 全部 82 条主角光环采集完成！", flush=True)
                    break

                if new_in_page == 0:
                    stale_scrolls += 1
                    if stale_scrolls >= 3:
                        print("[STOP] 连续 3 次滚动无新光环，已到达已解锁图鉴底部。", flush=True)
                        break
                else:
                    stale_scrolls = 0

                # 光标悬停左侧网格中央，向下滚动约 2 行
                scroll_x, scroll_y = int(w * 0.35), int(h * 0.50)
                sx, sy = CoordinateTransformer.capture_to_screen(hwnd, scroll_x, scroll_y, cap_w=w, cap_h=h) if hwnd else (scroll_x, scroll_y)
                nx, ny = ActionExecutor._to_normalized_coords(int(sx), int(sy))
                ActionExecutor._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)])
                time.sleep(0.08)
                for _ in range(wheel_steps_per_scroll):
                    executor.check_kill_switch()
                    _send_mouse_wheel(-120)
                    time.sleep(0.06)
                time.sleep(0.40)

        except (EmergencyAbortException, KeyboardInterrupt):
            print("[ABORT] 触发中断，已实时保存所有已采集数据。", flush=True)
        finally:
            _flush_progress()
            try:
                cap.stop()
            except Exception:
                pass

        report = {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "harvested_count": len(harvested),
            "total_halos": len(self.by_title),
            "items": harvested,
        }
        if write and harvested:
            print(f"[WRITE] 共计已原子更新 {len(harvested)} 条光环的 suitable_roles -> {self.weights_path}", flush=True)

        return report

    def run_watch(self, *, write: bool = True, poll_s: float = 0.25) -> Dict[str, Any]:
        """免管理员权限被动监视模式：你手动点选图鉴卡片，脚本 0.25s 实时抓帧自动识别并落盘。"""
        cap = get_shared_capture()
        if not cap.start():
            raise RuntimeError("未找到《崩坏：星穹铁道》窗口。")

        out_dir = PROJECT_ROOT / "captures" / "codex_halo_harvest"
        out_dir.mkdir(parents=True, exist_ok=True)
        stop_flag = out_dir / "stop.flag"
        if stop_flag.exists():
            stop_flag.unlink()
        (out_dir / "watch.pid").write_text(str(os.getpid()), encoding="utf-8")

        harvested: Dict[str, Dict[str, Any]] = {}
        report_path = out_dir / "report.json"
        if report_path.is_file():
            try:
                prev = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(prev.get("items"), dict):
                    harvested.update(prev["items"])
            except Exception:
                pass

        print(f"[WATCH] 免提权被动采集已启动（已有 {len(harvested)}/{len(self.by_title)} 条），请在游戏内依次点击光环卡片...", flush=True)
        last_title = ""
        try:
            while True:
                if stop_flag.exists():
                    print("[WATCH] 检测到 stop.flag，停止采集。", flush=True)
                    break
                frame = cap.capture_single_frame(timeout=1.5)
                if frame is not None and frame.size > 0:
                    parsed = self.parse_right_panel(frame)
                    title = parsed.get("matched_title")
                    if title and (title != last_title or title not in harvested):
                        last_title = title
                        prev_roles = (harvested.get(title) or {}).get("suitable_roles")
                        new_roles = parsed["suitable_roles"]
                        if title not in harvested or (len(new_roles) > len(prev_roles or [])):
                            harvested[title] = parsed
                            print(f"[{len(harvested):02d}/{len(self.by_title)}] {title} -> 适配角色={new_roles}", flush=True)
                            report = {
                                "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                                "harvested_count": len(harvested),
                                "total_halos": len(self.by_title),
                                "items": harvested,
                            }
                            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                            if write:
                                self.write_suitable_roles({k: v["suitable_roles"] for k, v in harvested.items()})
                time.sleep(poll_s)
        except KeyboardInterrupt:
            print("[WATCH] 收到 Ctrl+C，安全退出。", flush=True)
        finally:
            try:
                cap.stop()
            except Exception:
                pass

        return {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "harvested_count": len(harvested),
            "total_halos": len(self.by_title),
            "items": harvested,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="《主角光环图鉴》适配角色自动采集工具")
    parser.add_argument("--image", type=str, default="", help="对单张离线截图执行解析自检（不操作游戏）")
    parser.add_argument("--probe-current", action="store_true", help="抓取当前游戏窗口并解析右侧面板（不点击）")
    parser.add_argument("--live", action="store_true", help="自动点击遍历游戏内《主角光环图鉴》（需管理员权限穿透星铁 UIPI）")
    parser.add_argument("--watch", action="store_true", help="免管理员被动监视模式：你手动点卡片，脚本实时识别并写入")
    parser.add_argument("--write", action="store_true", help="将采集到的 suitable_roles 写回 protagonist_halo_weights.json")
    parser.add_argument("--device", type=str, default="auto", help="特征提取设备 (auto/cuda/cpu)")
    parser.add_argument("--min-sim", type=float, default=0.50, help="圆形头像匹配最低融合分阈值")
    args = parser.parse_args()

    harvester = HaloCodexHarvester(device=args.device, min_sim=args.min_sim)

    if args.image:
        img = _imread_unicode(Path(args.image))
        if img is None:
            print(f"[ERROR] 无法读取图片: {args.image}")
            return 1
        res = harvester.parse_right_panel(img)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.probe_current:
        cap = get_shared_capture()
        if not cap.start():
            print("[ERROR] 未找到游戏窗口")
            return 1
        try:
            frame = cap.capture_single_frame(timeout=2.0)
            if frame is None:
                print("[ERROR] 未取到画面")
                return 2
            res = harvester.parse_right_panel(frame)
            print(f"FRAME: {frame.shape[1]}x{frame.shape[0]}")
            print(json.dumps(res, ensure_ascii=False, indent=2))
        finally:
            cap.stop()
        return 0

    if args.watch:
        harvester.run_watch(write=args.write)
        return 0

    if args.live:
        if not is_admin():
            print("[WARN] 当前终端无管理员权限，点击可能被《崩坏：星穹铁道》UIPI 拦截！建议以管理员终端运行 --live，或改用免提权 --watch 模式。", flush=True)
        harvester.run_live(write=args.write)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
