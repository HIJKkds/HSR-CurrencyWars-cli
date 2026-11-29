# -*- coding: utf-8 -*-
"""真实模型冒烟（默认跳过）：加载 YOLO 并对合成帧推理，校验取框与计数一致。

启用方式：设置环境变量 RUN_SLOW_TESTS=1（需要 A:\YOLO 权重存在）
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

RUN = os.environ.get("RUN_SLOW_TESTS") == "1"


def _weights_available() -> bool:
    try:
        from core.infra.config import get_yolo_home
        return (Path(get_yolo_home()) / "runs" / "my_model" / "weights" / "best.pt").exists()
    except Exception:
        return False


@unittest.skipUnless(RUN and _weights_available(), "需要 RUN_SLOW_TESTS=1 且 YOLO 权重存在")
class TestModelsSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from core.perception.recognizer import LiveGameRecognizer
        cls.rec = LiveGameRecognizer(enable_metric=False, enable_ocr=False)
        cls.addClassCleanup(cls.rec.release)

    def test_recognize_and_count_on_synthetic_frame(self):
        frame = np.full((1080, 1920, 3), 32, dtype=np.uint8)
        detections = self.rec.recognize(frame)["detections"]
        self.assertIsInstance(detections, list)
        self.assertEqual(self.rec.count_detections(frame), len(detections))


if __name__ == "__main__":
    unittest.main()
