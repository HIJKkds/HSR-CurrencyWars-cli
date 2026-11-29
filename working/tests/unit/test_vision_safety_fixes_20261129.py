# -*- coding: utf-8 -*-
"""
tests/unit/test_vision_safety_fixes_20261129.py

针对 Batch 3 视觉感知安全止血与负优化移除的回归单测：
1. BUG-YOLO-02: 加载 metric_mobilenetv3.pt 异常时绝不覆写原权重文件；
2. BUG-YOLO-03: ONNX 输入 float16/float32 动态 cast + letterbox 居中对齐 + CPU 限幅 960；
3. OCR 缓存键尺寸隔离 (h,w + Blake2b) 与极低置信度不缓存；
4. slot_metric_matcher StopIteration 安全降级 (None 而非崩溃)。
"""
from __future__ import annotations

import sys
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

_WORKING_ROOT = Path(__file__).resolve().parents[2]
_YOLO_ROOT = _WORKING_ROOT.parent / "YOLO"
for _p in (str(_YOLO_ROOT), str(_WORKING_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import deep_metric.metric_engine as metric_engine_module
from deep_metric.metric_engine import DeepMetricEngine
from rapid_ocr.ocr_engine import RapidOCREngine, compute_roi_cache_fingerprint
from core.perception._recognizer.direct_onnx_yolo import DirectOnnxYoloRunner
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher


def _make_metric_engine_skeleton(tmp_path: Path, pt_file: Path) -> DeepMetricEngine:
    """构造一个未走 __init__ 的 DeepMetricEngine 骨架，仅触发 _init_model 的 PyTorch 分支。"""
    eng = DeepMetricEngine.__new__(DeepMetricEngine)
    eng._explicit_model = False
    eng.backbone_type = "mobilenet_v3"
    eng.embedding_dim = 576
    eng.input_size = (128, 128)
    eng.device = "cpu"
    eng.models_dir = tmp_path
    eng.pt_model_path = pt_file
    eng.onnx_model_path = tmp_path / "metric_mobilenetv3.onnx"  # 不存在，强制走 PyTorch 分支
    eng.dinov2_onnx_path = tmp_path / "dinov2_vits14.onnx"  # 不存在
    eng.model_path = pt_file
    eng.model = None
    eng.ort_session = None
    eng._ort_input_names = ()
    eng.backend = None
    return eng


class TestBugYolo02:
    def test_load_failure_does_not_overwrite_weights(self, tmp_path, monkeypatch):
        pt_file = tmp_path / "metric_mobilenetv3.pt"
        pt_file.write_bytes(b"dummy-weights")

        eng = _make_metric_engine_skeleton(tmp_path, pt_file)

        fake_net = mock.MagicMock()
        fake_net.embedding_dim = 576
        monkeypatch.setattr(metric_engine_module, "MetricEmbeddingNet", lambda **kw: fake_net)

        def fake_load(path, **kwargs):
            raise RuntimeError("corrupt weights")

        monkeypatch.setattr(metric_engine_module.torch, "load", fake_load)

        save_calls = []
        monkeypatch.setattr(metric_engine_module.torch, "save", lambda obj, path, **kw: save_calls.append(str(path)))

        eng._init_model()

        assert pt_file.read_bytes() == b"dummy-weights"
        assert save_calls == []
        assert eng.model is fake_net

    def test_fresh_init_writes_via_temp_atomic_replace(self, tmp_path, monkeypatch):
        pt_file = tmp_path / "metric_mobilenetv3.pt"  # 不存在 -> 全新初始化

        eng = _make_metric_engine_skeleton(tmp_path, pt_file)

        fake_net = mock.MagicMock()
        fake_net.embedding_dim = 576
        fake_net.state_dict.return_value = {"w": np.zeros(2, dtype=np.float32)}
        monkeypatch.setattr(metric_engine_module, "MetricEmbeddingNet", lambda **kw: fake_net)

        save_calls = []

        def fake_save(obj, path, **kwargs):
            save_calls.append(str(path))
            Path(path).write_bytes(b"init-weights")

        monkeypatch.setattr(metric_engine_module.torch, "save", fake_save)

        eng._init_model()

        assert pt_file.read_bytes() == b"init-weights"
        assert len(save_calls) == 1
        assert save_calls[0].endswith(".pt.tmp")


def _make_runner(monkeypatch, inp_type, provider="CPUExecutionProvider"):
    class _Stub:
        def __init__(self):
            self._inp_type = inp_type

        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=(1, 3, "h", "w"), type=self._inp_type)]

        def run(self, *_a, **k):
            return [np.zeros((1, 1, 6), dtype=np.float32)]

    monkeypatch.setattr(
        "core.perception._recognizer.direct_onnx_yolo.create_ort_session",
        lambda *a, **k: (_Stub(), provider),
    )
    return DirectOnnxYoloRunner(Path("dummy.onnx"), imgsz=800)


class TestBugYolo03:
    def test_onnx_input_dtype_cast_float16_vs_float32(self, monkeypatch):
        frame = np.full((100, 150, 3), 120, dtype=np.uint8)

        r16 = _make_runner(monkeypatch, "tensor(float16)")
        blob16, *_ = r16._preprocess(frame, 800)
        assert r16._input_dtype == np.float16
        assert blob16.dtype == np.float16

        r32 = _make_runner(monkeypatch, "tensor(float)")
        blob32, *_ = r32._preprocess(frame, 800)
        assert r32._input_dtype == np.float32
        assert blob32.dtype == np.float32

    def test_letterbox_dynamic_branch_centered(self, monkeypatch):
        runner = _make_runner(monkeypatch, "tensor(float)")
        frame = np.full((100, 150, 3), 120, dtype=np.uint8)
        imgsz = 700
        h, w = frame.shape[:2]
        r = min(imgsz / float(h), imgsz / float(w))
        nw, nh = int(round(w * r)), int(round(h * r))
        pad_w = (32 - (nw % 32)) % 32
        pad_h = (32 - (nh % 32)) % 32
        blob, _r, left, top = runner._preprocess(frame, imgsz)
        assert left == pad_w // 2
        assert top == pad_h // 2
        assert blob.shape[2] % 32 == 0 and blob.shape[3] % 32 == 0

    def test_cpu_imgsz_cap_raised_to_960(self, monkeypatch):
        runner = _make_runner(monkeypatch, "tensor(float)", provider="CPUExecutionProvider")
        assert runner._cpu_imgsz_cap == 960

    def test_detect_boxes_session_error_returns_empty(self, monkeypatch):
        class _BadStub:
            def get_inputs(self):
                return [SimpleNamespace(name="images", shape=(1, 3, "h", "w"), type="tensor(float)")]

            def run(self, *_a, **k):
                raise RuntimeError("inference boom")

        monkeypatch.setattr(
            "core.perception._recognizer.direct_onnx_yolo.create_ort_session",
            lambda *a, **k: (_BadStub(), "CPUExecutionProvider"),
        )
        runner = DirectOnnxYoloRunner(Path("dummy.onnx"), imgsz=800)
        frame = np.full((100, 150, 3), 120, dtype=np.uint8)
        assert runner.detect_boxes(frame) == []


class TestOcrCacheHardening:
    def test_cache_fingerprint_size_isolation(self):
        img_a = np.zeros((20, 40, 3), dtype=np.uint8)  # 宽扁
        img_b = np.zeros((40, 20, 3), dtype=np.uint8)  # 竖长，相同全零内容
        fa = compute_roi_cache_fingerprint(img_a)
        fb = compute_roi_cache_fingerprint(img_b)
        assert fa != fb
        assert fa.startswith("20x40:")
        assert fb.startswith("40x20:")
        # 相同尺寸相同内容 -> 指纹稳定 (缓存命中)
        assert compute_roi_cache_fingerprint(img_a) == fa
        # None / 空 -> 空串
        assert compute_roi_cache_fingerprint(None) == ""
        assert compute_roi_cache_fingerprint(np.empty((0, 0, 3), dtype=np.uint8)) == ""

    def test_low_confidence_result_not_cached(self):
        eng = RapidOCREngine.__new__(RapidOCREngine)
        eng.text_score_thresh = 0.70
        eng.max_cache_entries = 16
        eng._fingerprint_cache = OrderedDict()
        eng._cache_lock = threading.Lock()
        img = np.zeros((64, 160, 3), dtype=np.uint8)

        def fake_ocr(roi, use_det=True, use_cls=True):
            return [([[0, 0], [50, 0], [50, 20], [0, 20]], "88", 0.35)], 0.0

        eng.ocr = fake_ocr
        text, score = eng.recognize_roi(img, skip_detection=True, use_cache=True)
        assert (text, score) == ("", 0.0)
        assert len(eng._fingerprint_cache) == 0


class TestStopIterationSafeDegradation:
    def test_assemble_shortage_degrades_to_none(self):
        memo_hits = {0: [{"name": "cached", "similarity": 0.9}]}
        new_metric_results = [[{"name": "fresh", "similarity": 0.8}]]
        out = SlotMetricMatcher._assemble_metric_results(3, memo_hits, new_metric_results)
        assert len(out) == 3
        assert out[0] == memo_hits[0]
        assert out[1] == new_metric_results[0]
        assert out[2] is None

    def test_assemble_full_match(self):
        memo_hits = {}
        new_metric_results = [[{"name": "a"}], [{"name": "b"}]]
        out = SlotMetricMatcher._assemble_metric_results(2, memo_hits, new_metric_results)
        assert out == new_metric_results

