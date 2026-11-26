# -*- coding: utf-8 -*-
"""
web/perception.py - Web 看板视觉感知适配层 (修复 DEF-33)

改进点：
1. 移除独立的 StarRailCapture 实例，改用 get_shared_capture() 全局单例；
2. 废除 slot_y_rel = 0.05 错误顶部坐标，修正为底部商店区间 (y > 0.55)；
3. 复用主引擎 LiveGameRecognizer 的 slot_shop 空间检测框与角色识别结果。
"""
from __future__ import annotations

import os
import sys
import time
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    from core.infra.capture import StarRailCapture, get_shared_capture
except ImportError:
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from core.infra.capture import StarRailCapture, get_shared_capture

try:
    from core.perception.recognizer import LiveGameRecognizer
except ImportError:
    LiveGameRecognizer = None


class Perception:
    def __init__(self, portraits_dir: Optional[str] = None, recognizer: Optional[Any] = None):
        if portraits_dir is None:
            portraits_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "portraits")
        self.portraits_dir = portraits_dir
        # 按需创建：不再在初始化时于磁盘创建目录，推迟到实际保存肖像时按需 mkdir

        # 复用全局共享捕获器单例，杜绝多实例句柄冲突 (DEF-33)
        self.capturer = get_shared_capture()
        self._started = False
        self.recognizer = recognizer
        self.match_threshold = 0.80
        self._template_cache: Dict[str, np.ndarray] = {}
        self._template_signature = None
        self._template_check_ts = 0.0

        # 底部商店卡槽兜底相对坐标（修正 DEF-33：原 slot_y_rel=0.05 位于屏幕顶部，实际商店位于 y > 0.55）
        self.slot_y_rel = 0.58
        self.slot_h_rel = 0.32
        self.slot_w_rel = 0.12
        self.slot_x_centers_rel = [0.188, 0.359, 0.530, 0.701, 0.872]

    @property
    def is_running(self) -> bool:
        return self.capturer.is_running

    @property
    def window_title(self) -> str:
        return self.capturer.matched_title

    def find_game_window(self):
        _, title = self.capturer.find_game_window()
        return title

    def start(self) -> bool:
        self._started = bool(self.capturer.start())
        return self._started

    def stop(self) -> None:
        # capturer 为进程级共享单例 (get_shared_capture)，Web 停止捕获只解除自身占用标志，避免中断主控挂机
        self._started = False

    def get_latest_frame(self) -> Optional[np.ndarray]:
        return self.capturer.get_latest_frame(timeout=0.1)

    def _get_recognizer(self):
        if self.recognizer is None and LiveGameRecognizer is not None:
            try:
                self.recognizer = LiveGameRecognizer()
            except Exception as e:
                logger.warning(f"[Perception] 初始化 LiveGameRecognizer 失败，使用几何兜底: {e}")
        return self.recognizer

    def get_shop_slot_crop(self, frame: np.ndarray, slot_idx: int, report: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
        """获取指定商店槽位的裁剪图像：优先采用已有的 YOLO slot_shop 实时框，次优使用校准几何兜底 (修复 NEW-P1-03)"""
        if frame is None or frame.size == 0:
            return None

        # 优先使用主识别器的检测框
        rec = self._get_recognizer()
        if report is None and rec is not None:
            try:
                report = rec.process_and_identify(
                    frame,
                    save_session=False,
                    write_preview_file=False,
                    render_annotations=False,
                )
            except Exception:
                pass

        if report:
            h, w = frame.shape[:2]
            detections = report.get("detections", [])
            shop_boxes = [d["box"] for d in detections if d.get("class_name") == "slot_shop" and isinstance(d.get("box"), (list, tuple)) and len(d["box"]) >= 4]
            shop_boxes.sort(key=lambda b: float(b[0]))
            chosen_box = None
            if len(shop_boxes) >= 5 and 0 <= slot_idx < len(shop_boxes):
                chosen_box = shop_boxes[slot_idx]
            elif shop_boxes and 0 <= slot_idx < len(self.slot_x_centers_rel):
                expected_cx = self.slot_x_centers_rel[slot_idx] * w
                best_box = min(shop_boxes, key=lambda b: abs(((float(b[0]) + float(b[2])) * 0.5) - expected_cx))
                best_cx = (float(best_box[0]) + float(best_box[2])) * 0.5
                if abs(best_cx - expected_cx) <= w * 0.08:
                    chosen_box = best_box
            if chosen_box is not None:
                x1, y1, x2, y2 = (int(round(float(v))) for v in chosen_box[:4])
                x1 = max(0, min(w - 1, x1))
                y1 = max(0, min(h - 1, y1))
                x2 = max(x1 + 1, min(w, x2))
                y2 = max(y1 + 1, min(h, y2))
                return frame[y1:y2, x1:x2].copy()

        # 几何兜底（已校正为底部商店区间）
        h, w = frame.shape[:2]
        slot_w = int(self.slot_w_rel * w)
        slot_h = int(self.slot_h_rel * h)
        slot_y = int(self.slot_y_rel * h)
        cx = int(self.slot_x_centers_rel[slot_idx] * w)

        shift_x = int(0.02 * w)
        cx += shift_x
        narrow_w = int(slot_w * 0.75)

        x_start = max(0, cx - narrow_w // 2)
        x_end = min(w, cx + narrow_w // 2)
        y_start = max(0, slot_y)
        y_end = min(h, slot_y + slot_h)

        if x_end <= x_start or y_end <= y_start:
            return None
        return frame[y_start:y_end, x_start:x_end].copy()

    def _load_templates(self) -> Dict[str, np.ndarray]:
        """按目录 mtime 缓存模板特征，避免每秒重复读盘/解码 (F15d: 5s 最小检查间隔)"""
        if not os.path.isdir(self.portraits_dir):
            return {}
        now = time.monotonic()
        if self._template_check_ts > 0.0 and (now - self._template_check_ts) < 5.0:
            return self._template_cache
        self._template_check_ts = now
        try:
            files = sorted(
                f for f in os.listdir(self.portraits_dir)
                if f.lower().endswith(".png")
            )
        except OSError as e:
            logger.warning(f"[Perception Error] Failed to list templates: {e}")
            self._template_check_ts = 0.0
            return {}

        signature = tuple(
            (name, os.path.getmtime(os.path.join(self.portraits_dir, name)))
            for name in files
        )
        if signature == self._template_signature:
            return self._template_cache

        templates = {}
        for filename in files:
            char_name = filename[:-4]
            tpl_path = os.path.join(self.portraits_dir, filename)
            try:
                with open(tpl_path, "rb") as f:
                    bytes_data = f.read()
                ndarray = np.frombuffer(bytes_data, dtype=np.uint8)
                tpl = cv2.imdecode(ndarray, cv2.IMREAD_COLOR)
                if tpl is not None and tpl.size > 0:
                    templates[char_name] = self._feat_from_image(tpl)
            except Exception as e:
                logger.warning(f"[Perception Error] Failed to read template {tpl_path}: {e}")

        self._template_cache = templates
        self._template_signature = signature
        return templates

    @staticmethod
    def _image_similarity(image_a: np.ndarray, image_b: np.ndarray, size: int = 64) -> float:
        """固定尺寸灰度归一化相关度，避免同尺寸 matchTemplate 退化为 1x1"""
        if image_a is None or image_b is None or image_a.size == 0 or image_b.size == 0:
            return 0.0
        try:
            a = cv2.resize(image_a, (size, size), interpolation=cv2.INTER_AREA)
            b = cv2.resize(image_b, (size, size), interpolation=cv2.INTER_AREA)
            a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
            b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
            a -= a.mean()
            b -= b.mean()
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denom < 1e-6:
                return 0.0
            return float(np.sum(a * b) / denom)
        except Exception:
            return 0.0

    @staticmethod
    def _feat_from_image(image: np.ndarray, size: int = 64) -> Optional[np.ndarray]:
        """把图像归一化成 64x64 灰度去均值单位向量 (F15c: 同一套 resize/cvtColor/mean/norm 只做一次)"""
        if image is None or image.size == 0:
            return None
        try:
            a = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
            a -= a.mean()
            norm = float(np.linalg.norm(a))
            if norm < 1e-6:
                return None
            return a / norm
        except Exception:
            return None

    @staticmethod
    def _sim_from_feat(crop_feat: Optional[np.ndarray], template_feat: Optional[np.ndarray]) -> float:
        """两个归一化特征向量的点积，等价于 _image_similarity 的归一化相关度"""
        if crop_feat is None or template_feat is None:
            return 0.0
        try:
            return float(np.dot(crop_feat, template_feat))
        except Exception:
            return 0.0

    def recognize_shop(self) -> List[Optional[str]]:
        """识别 5 张商店卡槽：优先使用 LiveGameRecognizer，若未命中则结合模板对比 (修复 NEW-P1-03)"""
        frame = self.get_latest_frame()
        if frame is None or frame.size == 0:
            return [None] * 5

        rec = self._get_recognizer()
        report = None
        if rec is not None:
            try:
                report = rec.process_and_identify(
                    frame,
                    save_session=False,
                    write_preview_file=False,
                    render_annotations=False,
                )
                detections = report.get("detections", [])
                shop_slots = [d for d in detections if d.get("class_name") == "slot_shop"]
                shop_slots.sort(key=lambda d: d["box"][0])
                if len(shop_slots) >= 5:
                    results = []
                    for s in shop_slots[:5]:
                        match_info = s.get("match") or {}
                        name = match_info.get("canonical_name") or match_info.get("friendly_name") or s.get("role_name") or s.get("matched_name") or ""
                        results.append(name if name else None)
                    if any(results):
                        return results
            except Exception:
                pass

        # 模板匹配降级分支 (复用已有的 report 裁剪，避免重复调用 5 次模型前向推理)
        templates = self._load_templates()
        if not templates:
            return [None] * 5

        recognized = []
        for i in range(5):
            crop = self.get_shop_slot_crop(frame, i, report=report)
            if crop is None or crop.size == 0:
                recognized.append(None)
                continue

            # F15c: crop 每槽位只特征化一次，模板特征已在加载时预计算
            crop_feat = self._feat_from_image(crop)
            best_match = None
            highest_val = 0.0
            for char_name, tpl in templates.items():
                score = self._sim_from_feat(crop_feat, tpl)
                if score > highest_val:
                    highest_val = score
                    best_match = char_name

            recognized.append(best_match if highest_val >= self.match_threshold else None)

        return recognized

    def learn_shop_slot(self, char_name: str, slot_idx: int) -> bool:
        """从最新帧裁剪槽位并存为头像模板"""
        frame = self.get_latest_frame()
        if frame is None:
            logger.warning("[Perception Error] Cannot learn: No frame captured yet.")
            return False

        crop = self.get_shop_slot_crop(frame, slot_idx)
        if crop is None or crop.size == 0:
            logger.warning(f"[Perception Error] Cannot learn: Crop failed for slot {slot_idx}.")
            return False

        os.makedirs(self.portraits_dir, exist_ok=True)
        filepath = os.path.join(self.portraits_dir, f"{char_name}.png")
        try:
            is_success, im_buf_arr = cv2.imencode(".png", crop)
            if is_success:
                with open(filepath, "wb") as f:
                    f.write(im_buf_arr)
                logger.info(f"[Perception Learn] Saved template for '{char_name}' -> {filepath}")
                self._template_check_ts = 0.0
                return True
            else:
                logger.warning("[Perception Error] Failed to encode cropped image buffer.")
                return False
        except Exception as e:
            logger.exception(f"[Perception Error] Failed to write file path {filepath}: {e}")
            return False
