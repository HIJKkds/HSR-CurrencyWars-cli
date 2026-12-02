# -*- coding: utf-8 -*-
"""M1 Feature 1 tests: 15-class perception alignment, VisionSettings, OCR dispatch & visualizer palette."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.perception.recognizer import (
    CLASS_CN_NAMES,
    CLASS_NAMES,
    OCR_ENABLED_CLASSES,
    LiveGameRecognizer,
    _clean_numeric_tokens,
    parse_ocr_decision,
)
from core.perception.visualizer import (
    COLOR_PALETTE,
    _OCR_SEMANTIC_COLORS,
    ChineseLabelDrawer,
    render_full_annotations,
)
from core.settings import GLOBAL_SETTINGS, DeepMetricSettings, VisionSettings
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import MatchRuntimeState
from tests.support.fakes import FakeYoloModel


class _SpyOcrEngine:
    """Fake OCR engine recording skip_detection & clean_confusions arguments per ROI."""

    def __init__(self, roi_map=None, num_map=None, batch_map=None):
        self.roi_map = dict(roi_map or {})
        self.num_map = dict(num_map or {})
        self.batch_map = dict(batch_map or {})
        self.calls = []

    def _box_key(self, box):
        return tuple(int(v) for v in box[:4])

    def extract_gold(self, image, box=None, skip_detection=True, clean_confusions=True, use_cache=True):
        self.calls.append(("extract_gold", tuple(box), bool(skip_detection), bool(clean_confusions)))
        return self.num_map.get(self._box_key(box), 42)

    def extract_numbers(self, image, box=None, skip_detection=True, clean_confusions=True, use_cache=True):
        self.calls.append(("extract_numbers", tuple(box), bool(skip_detection), bool(clean_confusions)))
        return self.num_map.get(self._box_key(box))

    def recognize_roi(self, image, box=None, skip_detection=False, use_cache=True, clean_confusions=False):
        self.calls.append(("recognize_roi", tuple(box), bool(skip_detection), bool(clean_confusions)))
        return self.roi_map.get(self._box_key(box), ("", 0.0))

    def recognize_rois_bypass_batch(self, image, boxes, skip_detection=True, use_cache=True):
        self.calls.append(("batch", [tuple(b) for b in boxes], bool(skip_detection)))
        return [self.batch_map.get(self._box_key(b), ("", 0.0)) for b in boxes]


def _make_bare_recognizer(yolo_model, ocr_engine=None) -> LiveGameRecognizer:
    rec = LiveGameRecognizer.__new__(LiveGameRecognizer)
    rec.conf_thresh = 0.25
    rec.btn_battle_conf = 0.25
    rec.iou_thresh = 0.45
    rec.device = "cpu"
    rec.yolo_imgsz = GLOBAL_SETTINGS.vision.yolo_imgsz
    rec.yolo_model = yolo_model
    rec.metric_engine = None
    rec.ocr_engine = ocr_engine
    rec.font_drawer = None
    rec.save_session_default = False
    rec.write_preview_default = False
    rec.enable_metric = False
    rec.enable_ocr = ocr_engine is not None
    rec.enable_sub_recognition = True
    return rec


class TestM1PerceptionAlignment(unittest.TestCase):
    def test_vision_and_deep_metric_settings_defaults(self):
        self.assertIsInstance(GLOBAL_SETTINGS.vision, VisionSettings)
        self.assertEqual(GLOBAL_SETTINGS.vision.yolo_imgsz, 1280)
        self.assertIsInstance(GLOBAL_SETTINGS.deep_metric, DeepMetricSettings)
        self.assertEqual(GLOBAL_SETTINGS.deep_metric.backbone, "dinov2")
        self.assertEqual(GLOBAL_SETTINGS.deep_metric.embedding_dim, 384)

    def test_15_classes_ocr_and_visualizer_palette_complete(self):
        self.assertEqual(len(CLASS_NAMES), 15)
        self.assertEqual(len(CLASS_CN_NAMES), 15)
        for cid in range(15):
            self.assertIn(cid, CLASS_NAMES)
            self.assertIn(cid, CLASS_CN_NAMES)
            self.assertIn(cid, COLOR_PALETTE)
        for cname in ("num_hp", "num_stage", "slot_partner", "slot_special_shop"):
            self.assertIn(cname, OCR_ENABLED_CLASSES)
            self.assertIn(cname, _OCR_SEMANTIC_COLORS)

    def test_yolo_imgsz_1280_passed_to_model(self):
        recorded_kwargs = []

        class _SpyYolo(FakeYoloModel):
            def __call__(self, frame, **kwargs):
                recorded_kwargs.append(dict(kwargs))
                return super().__call__(frame, **kwargs)

        spy = _SpyYolo([])
        rec = _make_bare_recognizer(spy)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        rec.recognize(frame)
        self.assertEqual(recorded_kwargs[-1].get("imgsz"), 1280)

    def test_ocr_dispatch_for_all_new_15_classes_and_match_state_sync(self):
        hp_box = [1650, 20, 1730, 60]          # class 10: num_hp (top-right HUD)
        stage_box = [150, 20, 260, 56]         # class 11: num_stage (flat -> batched)
        partner_box = [400, 120, 760, 480]     # class 12: slot_partner (tall -> skip_detection=False)
        sp_flat_box = [820, 40, 1020, 76]      # class 14: slot_special_shop (flat -> batched)
        sp_tall_box = [820, 120, 1080, 420]    # class 14: slot_special_shop (tall -> skip_detection=False)
        btn_box = [1500, 900, 1720, 948]       # class 0: btn_battle (flat -> batched)

        ocr = _SpyOcrEngine(
            num_map={tuple(hp_box): 88},
            roi_map={
                tuple(partner_box): ("绯绯狐 1号 金币利息提升", 0.96),
                tuple(sp_tall_box): ("开拓力 30", 0.94),
            },
            batch_map={
                tuple(stage_box): ("I-3", 0.95),
                tuple(sp_flat_box): ("开拓力 45", 0.93),
                tuple(btn_box): ("出战", 0.98),
            },
        )
        yolo = FakeYoloModel([
            (10, 0.95, hp_box),
            (11, 0.95, stage_box),
            (12, 0.95, partner_box),
            (14, 0.95, sp_flat_box),
            (14, 0.95, sp_tall_box),
            (0, 0.95, btn_box),
        ])
        rec = _make_bare_recognizer(yolo, ocr_engine=ocr)
        frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        report = rec.recognize(frame, run_metric=False, run_ocr=True)

        extra = report["extra_info"]
        self.assertEqual(extra.get("hp"), 88)
        self.assertEqual(extra.get("stage_code"), "1-3")
        self.assertIn("绯绯狐", extra.get("partner_text", ""))
        self.assertEqual(extra.get("trailblaze_power"), 45)
        self.assertEqual(len(extra.get("special_shop_texts", [])), 2)

        partner_calls = [c for c in ocr.calls if c[0] == "recognize_roi" and c[1] == tuple(partner_box)]
        self.assertTrue(partner_calls)
        self.assertFalse(partner_calls[0][2], "multi-line slot_partner must use skip_detection=False")

        sp_tall_calls = [c for c in ocr.calls if c[0] == "recognize_roi" and c[1] == tuple(sp_tall_box)]
        self.assertTrue(sp_tall_calls)
        self.assertFalse(sp_tall_calls[0][2], "multi-line slot_special_shop must use skip_detection=False")

        # Verify downstream PerceptionContext & MatchRuntimeState integration
        with tempfile.TemporaryDirectory() as tmpdir:
            pdb = Path(tmpdir) / "partner_variants.json"
            pdb.write_text(
                json.dumps(
                    {
                        "by_variant_id": {
                            "feifeihu_1": {
                                "partner_name": "绯绯狐",
                                "display_label": "绯绯狐1号",
                                "effect_keywords": ["金币", "利息"],
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            ms = MatchRuntimeState(partner_db_path=pdb)
            ctx = PerceptionContext.from_recognizer_report(frame, report)
            changed = ms.update_from_perception(ctx)
            self.assertTrue(changed)
            self.assertEqual(ms.hp, 88)
            self.assertEqual(ms.stage, "1-3")
            self.assertIsNotNone(ms.partner)
            self.assertEqual(ms.partner.variant_id, "feifeihu_1")

    def test_multiline_tall_slot_cards_never_use_ocr_bypass_batch(self):
        """多行高卡片必须走 recognize_roi（skip_detection=False），严禁进入 skip_detection=True 批量旁路。"""
        from core.state_machine.nodes.shared_helpers import _extract_slot_ocr_if_needed

        class _TrackingOcr:
            def __init__(self) -> None:
                self.bypass_called = 0
                self.roi_called = 0

            def recognize_rois_bypass_batch(self, frame, boxes, use_cache=True):
                self.bypass_called += 1
                return [("单行文本", 0.9) for _ in boxes]

            def recognize_roi(self, frame, box=None):
                self.roi_called += 1
                return ("投资策略\n对首领造成额外伤害并可重选伙伴", 0.92)

        dummy_ocr = _TrackingOcr()
        rng = np.random.default_rng(42)
        ctx = PerceptionContext(
            frame=rng.integers(0, 255, size=(1080, 1920, 3), dtype=np.uint8),
            detections=[],
            extra_info={"ocr_engine": dummy_ocr},
        )
        # 2 张高尺寸多行卡片 (宽 300, 高 420 -> bh=420 > 64)
        tall_cards = [
            {"class_name": "slot_shop", "box": [200, 200, 500, 620]},
            {"class_name": "slot_shop", "box": [600, 200, 900, 620]},
        ]
        _extract_slot_ocr_if_needed(tall_cards, ctx)
        self.assertEqual(dummy_ocr.bypass_called, 0, "多行高卡片严禁进入 skip_detection=True 批量旁路")
        self.assertEqual(dummy_ocr.roi_called, 2)

    def test_num_hp_fallback_when_extract_numbers_missing(self):
        class _MinimalOcr:
            def recognize_roi(self, image, box=None, skip_detection=False, use_cache=True, clean_confusions=False):
                return ("7O", 0.9)

        hp_box = [130, 10, 190, 50]
        rec = _make_bare_recognizer(FakeYoloModel([(10, 0.92, hp_box)]), ocr_engine=_MinimalOcr())
        frame = np.full((200, 200, 3), 15, dtype=np.uint8)
        report = rec.recognize(frame, run_metric=False, run_ocr=True)
        self.assertEqual(report["extra_info"].get("hp"), 70)
        self.assertEqual(report["detections"][0]["extracted_value"], 70)

    def test_parse_ocr_decision_and_visualizer_all_15_classes(self):
        self.assertEqual(parse_ocr_decision("num_hp", "95")["extracted_value"], 95)
        self.assertEqual(parse_ocr_decision("num_stage", "阶段 2-4")["extracted_value"], "2-4")
        self.assertEqual(parse_ocr_decision("slot_partner", "绯绯狐1号")["extracted_value"], "绯绯狐1号")
        self.assertEqual(parse_ocr_decision("slot_special_shop", "开拓力 60")["extracted_value"], 60)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        targets = []
        for cid in range(15):
            cname = CLASS_NAMES[cid]
            x1 = 20 + (cid % 5) * 200
            y1 = 30 + (cid // 5) * 180
            t = {
                "index": cid + 1,
                "class_id": cid,
                "class_name": cname,
                "cn_name": CLASS_CN_NAMES[cid],
                "box": [x1, y1, x1 + 120, y1 + 80],
                "center": [x1 + 60, y1 + 40],
                "conf": 0.95,
            }
            if cname in OCR_ENABLED_CLASSES:
                t["ocr"] = {"raw_text": "10", "decision": parse_ocr_decision(cname, "10")}
            targets.append(t)

        drawer = ChineseLabelDrawer()
        out = render_full_annotations(drawer, frame, targets, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(out.shape, frame.shape)

        rec = _make_bare_recognizer(FakeYoloModel([]))
        vis = rec.draw_detections(frame, targets)
        self.assertEqual(vis.shape, frame.shape)

    def test_clean_numeric_tokens_preserves_alpha_words_like_boss(self):
        self.assertEqual(_clean_numeric_tokens("BOSS商店 50"), "BOSS商店 50")
        self.assertEqual(_clean_numeric_tokens("BOSS 5O"), "BOSS 50")
        self.assertEqual(_clean_numeric_tokens("S级商店 50"), "S级商店 50")
        self.assertEqual(_clean_numeric_tokens("I-3", allow_single_alpha=True), "1-3")

        sp_box = [820, 40, 1020, 76]
        ocr = _SpyOcrEngine(roi_map={tuple(sp_box): ("BOSS商店 50", 0.95)})
        rec = _make_bare_recognizer(FakeYoloModel([(14, 0.95, sp_box)]), ocr_engine=ocr)
        frame = np.full((200, 1200, 3), 24, dtype=np.uint8)
        report = rec.recognize(frame, run_metric=False, run_ocr=True)
        extra = report["extra_info"]
        self.assertEqual(extra.get("special_shop_texts"), ["BOSS商店 50"])
        self.assertEqual(extra.get("trailblaze_power"), 50)

    def test_deep_metric_core_descriptors_and_crop_region(self):
        """合并自已删除的高冗余测试：核心裁剪区域尺寸 + 空间色彩/结构描述子区分镜像布局。"""
        from deep_metric.metric_engine import DeepMetricEngine, crop_core_region

        img_a = np.zeros((100, 100, 3), dtype=np.uint8)
        img_a[20:80, 20:50] = (20, 40, 230)   # 左红
        img_a[20:80, 50:80] = (230, 40, 20)   # 右蓝
        img_b = np.zeros((100, 100, 3), dtype=np.uint8)
        img_b[20:80, 20:50] = (230, 40, 20)   # 左蓝
        img_b[20:80, 50:80] = (20, 40, 230)   # 右红

        core = crop_core_region(img_a, "items")
        self.assertEqual(core.shape[:2], (60, 60))

        # 全局直方图无法区分左右镜像色彩布局，2x2 空间直方图 + 核心结构 ZNCC 必须明显拉开差距
        sp_a = DeepMetricEngine.extract_spatial_color_histogram(img_a, category="items")
        sp_b = DeepMetricEngine.extract_spatial_color_histogram(img_b, category="items")
        self.assertEqual(sp_a.shape, (288,))
        self.assertLess(float(np.dot(sp_a, sp_b)), 0.30)

        st_a = DeepMetricEngine.extract_core_structure_vector(img_a, category="items")
        st_b = DeepMetricEngine.extract_core_structure_vector(img_b, category="items")
        self.assertEqual(st_a.shape, (1728,))
        self.assertLess(float(np.dot(st_a, st_b)), 0.35)
        self.assertAlmostEqual(float(np.dot(st_a, st_a)), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
