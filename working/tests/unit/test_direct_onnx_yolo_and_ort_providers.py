# -*- coding: utf-8 -*-
"""Unit tests for core/infra/ort_providers.py and core/perception/_recognizer/direct_onnx_yolo.py."""
from __future__ import annotations

import builtins
import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import core.infra.ort_providers as ort_providers
from core.perception._recognizer.direct_onnx_yolo import DirectOnnxYoloRunner


@pytest.fixture(autouse=True)
def _reset_cuda_probe_cache(monkeypatch):
    monkeypatch.setattr(ort_providers, "_CUDA_ORT_USABLE", None)
    yield
    monkeypatch.setattr(ort_providers, "_CUDA_ORT_USABLE", None)


class TestOrtProviders:
    def test_get_optimal_cpu_threads_explicit_and_clamping(self):
        assert ort_providers.get_optimal_cpu_threads(3) == 3
        assert ort_providers.get_optimal_cpu_threads(99) == 16
        assert ort_providers.get_optimal_cpu_threads(1) == 1

    def test_get_optimal_cpu_threads_auto_from_cpu_count(self, monkeypatch):
        monkeypatch.setattr(ort_providers.os, "cpu_count", lambda: 16)
        assert ort_providers.get_optimal_cpu_threads(None) == 8
        monkeypatch.setattr(ort_providers.os, "cpu_count", lambda: 4)
        assert ort_providers.get_optimal_cpu_threads(None) == 4
        monkeypatch.setattr(ort_providers.os, "cpu_count", lambda: 2)
        assert ort_providers.get_optimal_cpu_threads(0) == 4
        monkeypatch.setattr(ort_providers.os, "cpu_count", lambda: None)
        assert ort_providers.get_optimal_cpu_threads(None) == 4

    def test_select_ort_providers_auto_priority_with_cuda_usable(self, monkeypatch):
        fake_ort = SimpleNamespace(
            __version__="1.24.0",
            get_available_providers=lambda: [
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "OpenVINOExecutionProvider",
                "CPUExecutionProvider",
            ],
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setattr(ort_providers.os, "name", "nt")
        loaded_dlls = []
        monkeypatch.setattr(ctypes, "WinDLL", lambda dll: loaded_dlls.append(dll) or object())

        provs = ort_providers.select_ort_providers("auto")
        assert provs == [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
        assert loaded_dlls == ["cublasLt64_13.dll"]

    def test_cuda_dll_precheck_downgrade_on_missing_cublas(self, monkeypatch):
        fake_ort = SimpleNamespace(
            __version__="1.20.1",
            get_available_providers=lambda: [
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "OpenVINOExecutionProvider",
                "CPUExecutionProvider",
            ],
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setattr(ort_providers.os, "name", "nt")
        attempted = []

        def _fail_dll(name):
            attempted.append(name)
            raise OSError("DLL not found")

        monkeypatch.setattr(ctypes, "WinDLL", _fail_dll)

        provs = ort_providers.select_ort_providers("cuda")
        assert "CUDAExecutionProvider" not in provs
        assert provs == ["DmlExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider"]
        assert attempted == ["cublasLt64_12.dll", "cublasLt64_11.dll"]

        # Cached result should avoid re-probing WinDLL
        attempted.clear()
        assert ort_providers._is_cuda_ort_usable() is False
        assert attempted == []

    def test_select_ort_providers_explicit_modes_and_cpu_fallback(self, monkeypatch):
        fake_ort = SimpleNamespace(
            __version__="1.24.0",
            get_available_providers=lambda: [
                "DmlExecutionProvider",
                "OpenVINOExecutionProvider",
                "CPUExecutionProvider",
            ],
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

        assert ort_providers.select_ort_providers("dml") == ["DmlExecutionProvider", "CPUExecutionProvider"]
        assert ort_providers.select_ort_providers("directml") == ["DmlExecutionProvider", "CPUExecutionProvider"]
        assert ort_providers.select_ort_providers("cpu") == ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        assert ort_providers.select_ort_providers("openvino") == ["OpenVINOExecutionProvider", "CPUExecutionProvider"]

        # Without OpenVINO/DML -> pure CPU fallback
        fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
        assert ort_providers.select_ort_providers("auto") == ["CPUExecutionProvider"]
        assert ort_providers.select_ort_providers("cpu") == ["CPUExecutionProvider"]
        assert ort_providers.select_ort_providers("dml") == ["CPUExecutionProvider"]

    def test_select_ort_providers_when_onnxruntime_import_fails(self, monkeypatch):
        real_import = builtins.__import__
        monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)

        def _fake_import(name, *args, **kwargs):
            if name == "onnxruntime":
                raise ImportError("no onnxruntime")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _fake_import)
        assert ort_providers.select_ort_providers("auto") == ["CPUExecutionProvider"]

    def test_create_ort_session_configures_dml_options(self, monkeypatch):
        created_sessions = []

        class _FakeSessionOptions:
            def __init__(self):
                self.graph_optimization_level = None
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.enable_mem_pattern = True
                self.execution_mode = "PARALLEL"

        class _FakeInferenceSession:
            def __init__(self, path, sess_options=None, providers=None):
                self.path = path
                self.sess_options = sess_options
                self.providers = providers
                created_sessions.append(self)

            def get_providers(self):
                return list(self.providers or [])

        fake_ort = SimpleNamespace(
            SessionOptions=_FakeSessionOptions,
            GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL="ALL"),
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="SEQ"),
            InferenceSession=_FakeInferenceSession,
            get_available_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

        sess, active = ort_providers.create_ort_session("model.onnx", device="dml", cpu_threads=6)
        assert active == "DmlExecutionProvider"
        assert sess.sess_options.enable_mem_pattern is False
        assert sess.sess_options.execution_mode == "SEQ"
        assert sess.sess_options.intra_op_num_threads == 6
        assert sess.sess_options.inter_op_num_threads == 1


class _StubOrtSession:
    def __init__(self, shape, output=None):
        self._shape = shape
        self._output = output
        self.last_feed = None

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=self._shape)]

    def run(self, _output_names, feed):
        self.last_feed = feed
        if callable(self._output):
            return [self._output(feed)]
        return [self._output]


def _make_runner(monkeypatch, *, shape=(1, 3, "h", "w"), output=None, provider="CPUExecutionProvider", imgsz=800, class_names=None):
    stub = _StubOrtSession(list(shape), output=output)
    monkeypatch.setattr(
        "core.perception._recognizer.direct_onnx_yolo.create_ort_session",
        lambda *args, **kwargs: (stub, provider),
    )
    runner = DirectOnnxYoloRunner(
        Path("dummy.onnx"),
        imgsz=imgsz,
        class_names=class_names or {0: "hero_a", 1: "btn_battle"},
    )
    return runner, stub


class TestDirectOnnxYoloRunner:
    def test_preprocess_dynamic_stride32_and_fixed_square(self, monkeypatch):
        dyn_runner, _ = _make_runner(monkeypatch, shape=(1, 3, "h", "w"))
        frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
        blob, r, pad_x, pad_y = dyn_runner._preprocess(frame, 800)
        assert blob.dtype == np.float32
        assert blob.shape[0] == 1 and blob.shape[1] == 3
        assert blob.shape[2] % 32 == 0 and blob.shape[3] % 32 == 0
        assert pytest.approx(r, rel=1e-5) == 800.0 / 1920.0
        assert pad_x == 0 and pad_y == 15  # round(1080 * 800/1920)=450 -> pad_h=30 -> top=15
        assert 0.0 <= float(blob.min()) and float(blob.max()) <= 1.0

        fixed_runner, _ = _make_runner(monkeypatch, shape=(1, 3, 640, 640), provider="CUDAExecutionProvider")
        assert fixed_runner._fixed_hw == (640, 640)
        assert fixed_runner._cpu_imgsz_cap is None
        blob_f, rf, pxf, pyf = fixed_runner._preprocess(frame, 1280)
        assert blob_f.shape == (1, 3, 640, 640)
        assert pytest.approx(rf, rel=1e-5) == 640.0 / 1920.0
        assert pxf == 0 and pyf == 140  # (640 - 360) // 2

    def test_detect_boxes_unprojection_both_layouts_and_cpu_cap(self, monkeypatch):
        # 1920x1080 frame with imgsz=640 (scale=1/3, pad_x=0, pad_y=12 -> nh=360, padded to 384)
        # Target box in original image: (300, 150, 600, 450) -> in letterbox: x=[100,200], y=[62,162]
        # Center-wh: cx=150, cy=112, w=100, h=100
        pred_n_c = np.zeros((1, 10, 6), dtype=np.float32)
        pred_n_c[0, 0] = [150.0, 112.0, 100.0, 100.0, 0.90, 0.10]  # class 0
        pred_n_c[0, 1] = [400.0, 200.0, 60.0, 40.0, 0.05, 0.30]    # class 1 (btn_battle)

        runner, stub = _make_runner(monkeypatch, output=pred_n_c, provider="CPUExecutionProvider", imgsz=960)
        assert runner._cpu_imgsz_cap == 960
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Pass imgsz=1280 -> capped to 960 on CPU
        _ = runner.detect_boxes(frame, imgsz=1280)
        assert stub.last_feed["images"].shape[3] == 960

        # Explicit imgsz=640 -> check exact unprojection & dual threshold
        boxes = runner.detect_boxes(frame, conf_thresh=0.50, btn_battle_conf=0.25, imgsz=640)
        assert len(boxes) == 2
        c0 = [b for b in boxes if b[0] == 0][0]
        assert c0[3] == "hero_a"
        assert c0[2] == (300, 150, 600, 450)
        c1 = [b for b in boxes if b[0] == 1][0]
        assert c1[3] == "btn_battle"

        # Also verify transposed (1, 4+nc, N) layout
        pred_c_n = np.transpose(pred_n_c, (0, 2, 1))
        runner_t, _ = _make_runner(monkeypatch, output=pred_c_n, provider="CUDAExecutionProvider", imgsz=640)
        boxes_t = runner_t.detect_boxes(frame, conf_thresh=0.50, btn_battle_conf=0.25, imgsz=640)
        assert len(boxes_t) == 2
        assert [b for b in boxes_t if b[0] == 0][0][2] == (300, 150, 600, 450)

    def test_detect_boxes_nms_suppression_and_threshold_filtering(self, monkeypatch):
        # Two heavily overlapping boxes of class 0, plus one low-conf box
        pred = np.zeros((1, 10, 6), dtype=np.float32)
        pred[0, 0] = [200.0, 200.0, 100.0, 100.0, 0.92, 0.01]
        pred[0, 1] = [204.0, 204.0, 100.0, 100.0, 0.70, 0.01]
        pred[0, 2] = [400.0, 200.0, 80.0, 80.0, 0.30, 0.01]  # below conf_thresh=0.5
        runner, _ = _make_runner(monkeypatch, output=pred, provider="CUDAExecutionProvider", imgsz=640)
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        boxes = runner.detect_boxes(frame, conf_thresh=0.50, btn_battle_conf=0.50, iou_thresh=0.45)
        assert len(boxes) == 1
        assert pytest.approx(boxes[0][1], abs=1e-4) == 0.92

    @pytest.mark.parametrize(
        "bad_output",
        [
            None,
            np.zeros((0,), dtype=np.float32),
            np.zeros((1, 2, 3, 4), dtype=np.float32),
            np.zeros((1, 5, 4), dtype=np.float32),
            np.array([[[100.0, 100.0, 50.0, 50.0, 0.05, 0.05]]], dtype=np.float32),
        ],
    )
    def test_detect_boxes_empty_and_malformed_outputs(self, monkeypatch, bad_output):
        runner, _ = _make_runner(monkeypatch, output=bad_output, provider="CUDAExecutionProvider", imgsz=640)
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        assert runner.detect_boxes(frame, conf_thresh=0.25, btn_battle_conf=0.25) == []
