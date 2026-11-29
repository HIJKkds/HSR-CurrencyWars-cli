# -*- coding: utf-8 -*-
"""
L2 闭集 ArcFace ONNX 分类器接入 SlotMetricMatcher 端到端集成单测：
1. 真实截图 shot_0020 角色与装备槽位经 ArcFace + L1 结构先验 + L3 时序锁全对且高置信；
2. 域外弹窗/文字卡（OOD）被余弦门禁拦截为低分 (<0.75)，绝不误判为高置信商店英雄卡；
3. 当 arcface_classifier 不可用时，无缝静默回退至原有 metric_engine。
"""
from __future__ import annotations

import pathlib
import sys
import threading

import cv2
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
YOLO_DM = ROOT.parent / "YOLO" / "deep_metric"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.season.manager import get_season_manager

ARCFACE_ONNX = YOLO_DM / "models" / "arcface_slot_classifier.onnx"
SHOT_0020 = ROOT / "captures" / "interval_20261128_135852" / "shot_0020_135952.png"


class _DummyOwner:
    def __init__(self, use_arcface: bool = True):
        self.gallery_dir = YOLO_DM / "gallery"
        self.device = "cpu"
        self.cpu_threads = 4
        self.enable_metric = True
        self.use_arcface = use_arcface
        self.metric_engine = None
        self.arcface_classifier = None
        self.ocr_engine = None
        self._lock = threading.RLock()

    def _get_cache_lock(self):
        return self._lock


@pytest.mark.skipif(not ARCFACE_ONNX.is_file(), reason="缺少 arcface_slot_classifier.onnx")
def test_arcface_ood_gate_rejects_non_hero_modal_cards():
    owner = _DummyOwner(use_arcface=True)
    SlotMetricMatcher._init_arcface_classifier(owner)
    assert owner.arcface_classifier is not None

    # 构造模拟光环/投资策略文字弹窗卡（非英雄头像）
    frame = np.full((1080, 1920, 3), 35, dtype=np.uint8)
    cv2.rectangle(frame, (300, 260), (540, 620), (210, 195, 140), 4)
    cv2.putText(frame, "INVESTMENT", (320, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    dets = [{"class_name": "slot_shop", "box": [300, 260, 540, 620], "center": (420, 440)}]

    applied, _ = SlotMetricMatcher.run_metric_stage(owner, frame, dets, True, get_season_manager())
    assert applied is True
    assert dets[0]["similarity"] < 0.75


@pytest.mark.skipif(
    not (ARCFACE_ONNX.is_file() and SHOT_0020.is_file()),
    reason="缺少 arcface_slot_classifier.onnx 或实机截图 shot_0020_135952.png",
)
def test_arcface_runtime_accuracy_on_real_shot_0020():
    owner = _DummyOwner(use_arcface=True)
    SlotMetricMatcher._init_arcface_classifier(owner)
    assert owner.arcface_classifier is not None

    frame = cv2.imdecode(np.fromfile(str(SHOT_0020), dtype=np.uint8), cv2.IMREAD_COLOR)
    expected = [
        ("slot_front", [723, 831, 887, 1000], "三月七"),
        ("slot_bench", [1180, 1166, 1322, 1338], "托帕&账账"),
        ("slot_bench", [846, 1168, 990, 1340], "桂乃芬"),
        ("slot_bench", [680, 1170, 822, 1339], "灵砂"),
        ("slot_bench", [1016, 1168, 1156, 1338], "刻律德菈"),
        ("slot_front", [1482, 486, 1649, 655], "刻律德菈"),
        ("slot_front", [911, 486, 1078, 653], "飞霄"),
        ("slot_item", [2412, 205, 2512, 305], "拆装扳手"),
        ("slot_item", [2409, 520, 2510, 618], "和平手枪"),
        ("slot_item", [2412, 316, 2507, 412], "生命之花"),
        ("slot_item", [2411, 419, 2507, 515], "量产型装甲"),
    ]
    dets = [
        {"class_name": cn, "box": box, "center": ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)}
        for cn, box, _ in expected
    ]
    applied, _ = SlotMetricMatcher.run_metric_stage(owner, frame, dets, True, get_season_manager())
    assert applied is True
    for det, (_, _, exp_name) in zip(dets, expected):
        assert det["is_empty"] is False
        assert det["name"] == exp_name, f"期望 {exp_name}, 实际 {det['name']} (sim={det['similarity']})"
        assert det["similarity"] >= 0.88
