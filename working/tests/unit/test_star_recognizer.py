# -*- coding: utf-8 -*-
"""tests/unit/test_star_recognizer.py - 去背景 1~4 星透明模板与星级识别器单测。"""
from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from core.decision.mechanics.ledger_models import DiscrepancyArbiter
from core.decision.mechanics.traits import StarLevel
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.perception._recognizer.star_recognizer import (
    DEFAULT_STAR_TEMPLATE_DIR,
    StarTemplateRecognizer,
)


def _compose_star_on_slot(
    star_k: int,
    slot_w: int = 138,
    slot_h: int = 166,
    bg_bgr: tuple[int, int, int] = (72, 68, 76),
    scale_mult: float = 1.0,
) -> np.ndarray:
    canvas = np.zeros((slot_h, slot_w, 3), dtype=np.uint8)
    canvas[:, :] = bg_bgr
    # 模拟角色领口与底部灰条
    canvas[int(slot_h * 0.93) :, :] = (128, 120, 125)
    rng = np.random.default_rng(100 + star_k)
    noise = rng.integers(-12, 13, size=canvas.shape, dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    t_path = DEFAULT_STAR_TEMPLATE_DIR / f"star_{star_k}.png"
    arr = np.fromfile(str(t_path), dtype=np.uint8)
    tmpl = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    th0, tw0 = tmpl.shape[:2]
    target_h = max(10, int(round(slot_h * 0.145 * scale_mult)))
    target_w = max(10, int(round(tw0 * (target_h / float(th0)))))
    resized = cv2.resize(tmpl, (target_w, target_h), interpolation=cv2.INTER_AREA)

    ox = max(0, (slot_w - target_w) // 2)
    oy = max(0, int(round(slot_h * 0.84 - target_h * 0.5)))
    ox2 = min(slot_w, ox + target_w)
    oy2 = min(slot_h, oy + target_h)
    sub = resized[: oy2 - oy, : ox2 - ox]
    alpha = sub[:, :, 3:4].astype(np.float32) / 255.0
    roi = canvas[oy:oy2, ox:ox2].astype(np.float32)
    canvas[oy:oy2, ox:ox2] = np.clip(sub[:, :, :3].astype(np.float32) * alpha + roi * (1.0 - alpha), 0, 255).astype(
        np.uint8
    )
    return canvas


class TestStarTemplateRecognizer(unittest.TestCase):
    def test_rgba_templates_exist_and_transparent_background(self) -> None:
        widths = []
        for k in (1, 2, 3, 4):
            p = DEFAULT_STAR_TEMPLATE_DIR / f"star_{k}.png"
            self.assertTrue(p.is_file(), f"Missing template: {p}")
            arr = np.fromfile(str(p), dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            self.assertEqual(im.ndim, 3)
            self.assertEqual(im.shape[2], 4)
            # 四角背景必须完全透明
            self.assertEqual(int(im[0, 0, 3]), 0)
            self.assertEqual(int(im[0, -1, 3]), 0)
            self.assertEqual(int(im[-1, 0, 3]), 0)
            self.assertEqual(int(im[-1, -1, 3]), 0)
            widths.append(int(im.shape[1]))
        self.assertEqual(widths, sorted(widths))
        self.assertGreater(widths[3], widths[2])
        self.assertGreater(widths[2], widths[1])
        self.assertGreater(widths[1], widths[0])

    def test_recognize_1_to_4_stars_across_scales_and_backgrounds(self) -> None:
        rec = StarTemplateRecognizer.get_default()
        self.assertTrue(rec.is_ready)

        configs = [
            (138, 166, (65, 60, 75), 1.0),
            (108, 130, (140, 125, 115), 0.95),
            (180, 216, (40, 45, 55), 1.05),
        ]
        for sw, sh, bg, sm in configs:
            for k in (1, 2, 3, 4):
                crop = _compose_star_on_slot(k, slot_w=sw, slot_h=sh, bg_bgr=bg, scale_mult=sm)
                est = rec.estimate_from_slot_crop(crop)
                self.assertEqual(
                    est.star,
                    k,
                    f"Failed at size=({sw}x{sh}), star={k}: got {est.star}, scores={est.raw_scores}, peaks={est.detected_peaks}",
                )
                self.assertGreaterEqual(est.confidence, 0.55)
                self.assertAlmostEqual(sum(est.probs.values()), 1.0, places=2)

        # 同时验证冰蓝/青色发光星标（实机蓝框角色 1~4 星）
        for k in (1, 2, 3, 4):
            gold_crop = _compose_star_on_slot(k, slot_w=152, slot_h=156, bg_bgr=(60, 62, 70), scale_mult=1.0)
            cyan_crop = gold_crop[:, :, ::-1].copy()
            est_c = rec.estimate_from_slot_crop(cyan_crop)
            self.assertEqual(est_c.star, k, f"Cyan star={k} failed: got {est_c.star}, scores={est_c.raw_scores}")
            self.assertGreaterEqual(est_c.confidence, 0.55)

    def test_estimate_star_from_roi_and_arbiter_support_4_star(self) -> None:
        crop4 = _compose_star_on_slot(4, slot_w=138, slot_h=166)
        probs = SlotMetricMatcher.estimate_star_from_roi(crop4, [0, 0, 138, 166])
        self.assertEqual(max(probs, key=probs.get), 4)

        arb = DiscrepancyArbiter(k_consecutive=2, conf_thresh=0.75)
        s = 3
        for _ in range(2):
            s = arb.arbitrate("hero_1", s, {1: 0.01, 2: 0.01, 3: 0.03, 4: 0.95}, {4: 1.0})
        self.assertEqual(s, int(StarLevel.STAR_4))


if __name__ == "__main__":
    unittest.main()
