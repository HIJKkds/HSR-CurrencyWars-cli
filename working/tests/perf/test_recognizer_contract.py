# -*- coding: utf-8 -*-
"""识别器新增契约（F5 / F4b）：取框计数一致性 + 预览落盘开关。"""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.support.fakes import FakeYoloModel


def make_bare_recognizer():
    """绕过 __init__ 的重模型加载，构造只含所需字段的识别器"""
    from core.perception.recognizer import LiveGameRecognizer
    from core.settings import GLOBAL_SETTINGS
    rec = LiveGameRecognizer.__new__(LiveGameRecognizer)
    rec.conf_thresh = 0.5
    rec.btn_battle_conf = 0.3
    rec.iou_thresh = 0.45
    rec.device = "cpu"
    rec.metric_engine = None
    rec.ocr_engine = None
    rec.font_drawer = None
    rec.save_session_default = False
    rec.output_base = Path("captures")
    return rec


class TestRecognizerCount(unittest.TestCase):
    def test_count_detections_equals_recognize(self):
        rec = make_bare_recognizer()
        # 2 个保留框（0.9 / 0.35 > 阈值），1 个被逐类阈值过滤（0.2 < 0.3）
        rec.yolo_model = FakeYoloModel([
            (0, 0.90, [10, 10, 50, 50]),
            (0, 0.20, [60, 60, 90, 90]),
            (0, 0.35, [100, 100, 140, 140]),
        ])
        frame = np.zeros((180, 320, 3), dtype=np.uint8)

        detections = rec.recognize(frame)["detections"]
        self.assertEqual(len(detections), 2)
        self.assertEqual(rec.count_detections(frame), len(detections))
        self.assertEqual([d["conf"] for d in detections], [0.9, 0.35])
        # 框坐标应完成取整与边界裁剪
        self.assertEqual(detections[0]["box"], [10, 10, 50, 50])
        self.assertEqual(detections[0]["center"], [30, 30])

    def test_count_detections_handles_empty_input(self):
        rec = make_bare_recognizer()
        rec.yolo_model = FakeYoloModel([])
        self.assertEqual(rec.count_detections(None), 0)
        self.assertEqual(rec.count_detections(np.zeros((0, 0, 3), dtype=np.uint8)), 0)
        self.assertEqual(rec.count_detections(np.zeros((10, 10, 3), dtype=np.uint8)), 0)


class TestPreviewFlag(unittest.TestCase):
    def _build(self, tmp: Path):
        rec = make_bare_recognizer()
        rec.output_base = tmp
        rec.recognize = lambda frame: {
            "detections": [], "ocr_results": [], "resolution": (320, 180), "extra_info": {},
        }
        rec._render_full_annotations = lambda frame, targets, *a, **k: frame.copy()
        return rec

    def test_write_preview_false_skips_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = self._build(Path(tmpdir))
            frame = np.zeros((180, 320, 3), dtype=np.uint8)
            report = rec.process_and_identify(frame, "unit", save_session=False, write_preview_file=False)
            self.assertEqual(report["annotated_path"], "")
            self.assertFalse((Path(tmpdir) / "live_preview.jpg").exists())

    def test_write_preview_none_keeps_default_behavior(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = self._build(Path(tmpdir))
            frame = np.zeros((180, 320, 3), dtype=np.uint8)
            report = rec.process_and_identify(frame, "unit", save_session=False)
            preview = Path(tmpdir) / "live_preview.jpg"
            self.assertTrue(preview.exists(), "默认行为仍应写 live_preview.jpg")
            self.assertTrue(report["annotated_path"].endswith("live_preview.jpg"))
            self.assertGreater(preview.stat().st_size, 0)

    def test_process_and_identify_removes_legacy_alias_and_forwards_flags(self):
        import tempfile
        from core.perception.recognizer import LiveGameRecognizer
        self.assertFalse(hasattr(LiveGameRecognizer, "process_single_frame"))
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = self._build(Path(tmpdir))
            frame = np.zeros((180, 320, 3), dtype=np.uint8)
            report = rec.process_and_identify(frame, source_name="unit_alias_removed", save_session=False, write_preview_file=False)
            self.assertEqual(report["annotated_path"], "")
            self.assertFalse((Path(tmpdir) / "live_preview.jpg").exists())


if __name__ == "__main__":
    unittest.main()
