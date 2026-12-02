# -*- coding: utf-8 -*-
"""tests/unit/test_vram_and_api_stability.py - 显存回收与 FastAPI 序列化稳定性回归。

覆盖 Batch 1 性能 / 显存 / 接口稳定性修复：
1. 空闲态多次轮询 /api/v1/engine/lineup-model 只实例化 1 次 CurrencyWarPolicyEngine；
2. capture_once() 返回含 np.ndarray(annotated_frame) 的 report 仍可 JSON 序列化（不触发 ASGI 500）；
3. EngineService.start() 前自动释放旧 _recognizer，stop()/emergency_abort() 后无残留识别器；
4. YoloRuntime.release() 清空组件资源并触发 gc.collect() / CUDA 缓存回收；
5. LiveGameRecognizer 对 metric_engine(DINOv2) 的懒加载透明代理与旧用法 100% 兼容；
6. DeepMetricEngine.release() 清理模型 / ORT 会话 / 特征缓存 / CUDA 缓存。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import types
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _detected_status():
    from api.schemas import GameProcessStatus

    return GameProcessStatus(
        detected=True,
        process_running=True,
        window_found=True,
        pid=1234,
        hwnd=9999,
        window_title="崩坏：星穹铁道",
        width=1920,
        height=1080,
        message="已检测到《崩坏：星穹铁道》",
        checked_at=1.0,
    )


def _make_service():
    from api.engine_service import EngineService
    from api.event_bus import EventBus
    from api.game_detector import GameProcessDetector
    from api.season_service import SeasonDataService

    bus = EventBus()
    detector = GameProcessDetector(event_bus=bus, custom_probe=_detected_status)
    season = SeasonDataService(project_root=ROOT, event_bus=bus)
    return EngineService(
        event_bus=bus,
        game_detector=detector,
        season_service=season,
        project_root=ROOT,
    )


def _make_app():
    from api.server import create_app

    return create_app(
        project_root=ROOT,
        custom_game_probe=_detected_status,
        enable_watcher=False,
    )


def _make_bare_recognizer():
    """构造跳过重型模型初始化的识别器骨架，仅用于懒加载/释放逻辑单测。"""
    from core.perception.recognizer import LiveGameRecognizer

    rec = LiveGameRecognizer.__new__(LiveGameRecognizer)
    rec.enable_metric = True
    rec.enable_ocr = False
    rec.gallery_dir = ROOT / "gallery"
    rec.device = "cpu"
    rec.backbone_type = "mobilenet_v3"
    rec.cpu_threads = 4
    rec.metric_engine = None
    rec.arcface_classifier = None
    rec.yolo_model = None
    rec._cache_lock = threading.RLock()
    rec._lazy_metric_default = True
    rec._metric_engine_deferred = False
    rec._metric_engine_init_failed = False
    rec._last_metric_cfg_sig = None
    rec._last_frame_gray_thumb = None
    rec._last_recognition_result = None
    rec._roi_ocr_memo = {}
    rec._slot_metric_memo = {}
    return rec


def _fake_torch():
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=mock.Mock(),
            ipc_collect=mock.Mock(),
        )
    )


# ---------------------------------------------------------------------
# 1. 只读阵容模型引擎缓存：空闲态多次轮询只实例化一次
# ---------------------------------------------------------------------
class TestReadonlyPolicyEngineCache:
    def test_lineup_model_endpoint_reuses_single_engine_when_idle(self):
        from fastapi.testclient import TestClient

        created = []

        class _FakePolicyEngine:
            def __init__(self):
                created.append(self)
                self.lineup_model_scorer = None
                self.main_bond = ""
                self.support_bond = ""
                self.active_guide_summary = {}

            def get_active_support_bonds(self):
                return ()

            def get_lineup_commitment_snapshot(self):
                return {}

        app = _make_app()
        with mock.patch(
            "core.decision.currency_war_policy.CurrencyWarPolicyEngine", _FakePolicyEngine
        ):
            with TestClient(app) as client:
                for _ in range(4):
                    resp = client.get("/api/v1/engine/lineup-model")
                    assert resp.status_code == 200, resp.text
                assert len(created) == 1, f"空闲态重复实例化 {len(created)} 次策略引擎"
                # shutdown 后缓存应被清理，避免进程残留 ONNX 会话
                svc = app.state.ctx.engine_service
                assert svc._readonly_policy_engine is created[0]
        assert app.state.ctx.engine_service._readonly_policy_engine is None

    def test_service_reuses_runner_policy_engine_while_running(self):
        svc = _make_service()
        runner_engine = types.SimpleNamespace(lineup_model_scorer=None)
        svc._runner = types.SimpleNamespace(policy_engine=runner_engine)
        assert svc.get_readonly_policy_engine() is runner_engine
        assert svc.get_readonly_policy_engine() is runner_engine
        assert svc._readonly_policy_engine is None


# ---------------------------------------------------------------------
# 2. capture_once 的 np.ndarray report 必须可 JSON 序列化（ASGI 不 500）
# ---------------------------------------------------------------------
class TestCaptureJsonStability:
    def test_capture_endpoint_serializes_ndarray_report(self):
        from fastapi.testclient import TestClient

        app = _make_app()
        frame = np.zeros((48, 64, 3), dtype=np.uint8)

        class _FakeCapture:
            is_running = False

            def capture_single_frame(self):
                return frame

        class _FakeRecognizer:
            def process_and_identify(self, _frame):
                return {
                    "source": "capture",
                    "resolution": {"width": 64, "height": 48},
                    "detections": [],
                    "raw_frame": frame,
                    "annotated_frame": frame,
                    "performance": {"total_pipeline_ms": 1.0},
                    "nested": {"frames": [frame]},
                    "gold": np.int64(42),
                }

        with mock.patch(
            "core.infra.capture.get_shared_capture", return_value=_FakeCapture()
        ), mock.patch(
            "core.perception.recognizer.LiveGameRecognizer", return_value=_FakeRecognizer()
        ):
            with TestClient(app) as client:
                resp = client.post("/api/v1/engine/capture")
                assert resp.status_code == 200, resp.text
                payload = resp.json()

        assert payload["ok"] is True
        summary = payload["summary"]
        assert summary["annotated_frame"]["__type__"] == "ndarray"
        assert summary["annotated_frame"]["shape"] == [48, 64, 3]
        assert summary["annotated_frame"]["omitted"] is True
        assert summary["raw_frame"]["shape"] == [48, 64, 3]
        assert summary["nested"]["frames"][0]["shape"] == [48, 64, 3]
        assert summary["gold"] == 42
        json.dumps(payload)  # 双重保证：纯 JSON 可序列化

    def test_sanitize_for_json_handles_nan_datetime_path_and_objects(self):
        from datetime import datetime

        from api.engine_service import sanitize_for_json

        raw = {
            "frame": np.zeros((3, 4, 3), dtype=np.uint8),
            "nan": float("nan"),
            "inf": float("inf"),
            "when": datetime(2026, 1, 2, 3, 4, 5),
            "path": Path("captures/x.jpg"),
            "obj": object(),
            "tuple": (1, np.float32(2.5)),
        }
        clean = sanitize_for_json(raw)
        json.dumps(clean)
        assert clean["frame"] == {
            "__type__": "ndarray",
            "shape": [3, 4, 3],
            "dtype": "uint8",
            "omitted": True,
        }
        assert clean["nan"] is None
        assert clean["inf"] is None
        assert clean["when"].startswith("2026-01-02T03:04:05")
        assert clean["path"] == "captures\\x.jpg"
        assert isinstance(clean["obj"], str)
        assert clean["tuple"] == [1, 2.5]


# ---------------------------------------------------------------------
# 3. EngineService 生命周期：start 前释放旧识别器，stop/abort 后不留残留
# ---------------------------------------------------------------------
class TestEngineServiceRecognizerLifecycle:
    def test_start_releases_previous_recognizer_before_new_runner(self):
        svc = _make_service()
        stale = mock.MagicMock()
        svc._recognizer = stale
        runner = mock.MagicMock()
        runner.policy_engine = None
        with mock.patch(
            "core.state_machine.runner.CurrencyWarGameRunner", return_value=runner
        ) as runner_cls:
            status = svc.start(dry_run=True)
        assert runner_cls.call_count == 1
        assert status.state == "running"
        stale.release.assert_called_once()
        assert svc._recognizer is None
        assert svc._runner is runner
        runner.start.assert_called_once()

    def test_stop_and_abort_release_cached_recognizer(self):
        svc = _make_service()
        rec1 = mock.MagicMock()
        svc._recognizer = rec1
        svc.stop()
        rec1.release.assert_called_once()
        assert svc._recognizer is None

        rec2 = mock.MagicMock()
        svc._recognizer = rec2
        svc.emergency_abort()
        rec2.release.assert_called_once()
        assert svc._recognizer is None

    def test_shutdown_clears_readonly_policy_engine_cache(self):
        svc = _make_service()
        engine = types.SimpleNamespace()
        svc._readonly_policy_engine = engine
        svc._recognizer = mock.MagicMock()
        svc.shutdown()
        assert svc._readonly_policy_engine is None
        assert svc._recognizer is None


# ---------------------------------------------------------------------
# 4. YoloRuntime.release：显式释放组件 + gc / CUDA 缓存回收
# ---------------------------------------------------------------------
class TestYoloRuntimeRelease:
    def test_release_cleans_components_and_reclaims_cuda(self):
        from core.perception._recognizer import yolo_runtime as runtime_mod
        from core.perception._recognizer.yolo_runtime import YoloRuntime

        released = []

        class _Releasable:
            def __init__(self, tag):
                self.tag = tag

            def release(self):
                released.append(self.tag)

        class _ArcFaceLike:
            def __init__(self):
                self.sess = object()
                self.empty_sess = object()

        arc = _ArcFaceLike()
        owner = types.SimpleNamespace(
            yolo_model=_Releasable("yolo"),
            metric_engine=_Releasable("metric"),
            arcface_classifier=arc,
            ocr_engine=object(),
            capturer=object(),
            _roi_ocr_memo={"a": 1},
            _last_recognition_result={"detections": []},
        )
        fake_torch = _fake_torch()
        gc_mock = mock.Mock()
        with mock.patch.object(runtime_mod, "gc", gc_mock), mock.patch.dict(
            sys.modules, {"torch": fake_torch}
        ):
            YoloRuntime.release(owner)

        assert released == ["yolo", "metric"]
        assert gc_mock.collect.called
        assert fake_torch.cuda.empty_cache.called
        assert fake_torch.cuda.ipc_collect.called
        assert arc.sess is None and arc.empty_sess is None
        assert owner.yolo_model is None
        assert owner.metric_engine is None
        assert owner.arcface_classifier is None
        assert owner.ocr_engine is None
        assert owner.capturer is None
        assert owner._roi_ocr_memo == {}

    def test_release_lazy_proxy_never_triggers_engine_init(self):
        from core.perception._recognizer.yolo_runtime import YoloRuntime

        rec = _make_bare_recognizer()
        rec._defer_metric_engine()
        proxy = rec.metric_engine
        assert proxy is not None
        rec._ensure_metric_engine = mock.Mock(side_effect=AssertionError("释放流程不得初始化 DINOv2"))
        with mock.patch.dict(sys.modules, {"torch": _fake_torch()}):
            YoloRuntime.release(rec)
        assert rec.metric_engine is None
        assert proxy._owner_ref is None


# ---------------------------------------------------------------------
# 5. LiveGameRecognizer metric_engine(DINOv2) 懒加载与旧用法兼容
# ---------------------------------------------------------------------
class TestLazyMetricEngine:
    def test_defer_exposes_transparent_proxy_without_loading_dinov2(self):
        from core.perception.recognizer import _LazyMetricEngineProxy

        rec = _make_bare_recognizer()
        rec._defer_metric_engine()
        proxy = rec.metric_engine
        assert isinstance(proxy, _LazyMetricEngineProxy)
        assert proxy is not None and bool(proxy) is True
        # 读取 gallery.categories 属于每帧热路径，绝不能触发 CUDA 初始化
        assert proxy.gallery.categories == ()
        assert bool(proxy.gallery) is False
        assert rec._peek_metric_engine() is None
        assert rec._metric_engine_deferred is True

    def test_first_engine_use_lazily_builds_and_forwards(self):
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        rec = _make_bare_recognizer()
        rec._defer_metric_engine()
        proxy = rec.metric_engine
        queried = []

        class _FakeEngine:
            def query_batch(self, crops, **_kwargs):
                queried.append(len(crops))
                return [[] for _ in crops]

        fake_engine = _FakeEngine()
        init_calls = []

        def _fake_init(owner):
            init_calls.append(1)
            owner.metric_engine = fake_engine

        with mock.patch.object(SlotMetricMatcher, "init_metric_engine", side_effect=_fake_init):
            result = proxy.query_batch([np.zeros((8, 8, 3), dtype=np.uint8)])

        assert result == [[]]
        assert init_calls == [1]
        assert queried == [1]
        assert rec.metric_engine is fake_engine
        assert rec._metric_engine_deferred is False
        # 再次使用直接命中真实引擎，不再重复初始化
        with mock.patch.object(SlotMetricMatcher, "init_metric_engine", side_effect=_fake_init):
            rec.metric_engine.query_batch([])
        assert init_calls == [1]

    def test_lazy_init_failure_degrades_to_empty_candidates(self):
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        rec = _make_bare_recognizer()
        rec._defer_metric_engine()
        proxy = rec.metric_engine
        init_calls = []

        def _failing_init(owner):
            init_calls.append(1)
            owner.metric_engine = None

        two_crops = [np.zeros((5, 5, 3), dtype=np.uint8)] * 2
        with mock.patch.object(
            SlotMetricMatcher, "init_metric_engine", side_effect=_failing_init
        ):
            assert proxy.query_batch(two_crops) == [[], []]
            assert proxy.query_batch([]) == []
            assert proxy.gallery.categories == ()
            assert proxy.configure(gemm_accel=True) is None
            # 代理占位必须保留：调用方二次访问 owner.metric_engine 时绝不能拿到 None
            assert rec.metric_engine is proxy

        assert init_calls == [1], "懒加载失败后不得每帧重复重试构建"
        assert rec._metric_engine_init_failed is True

    def test_init_defers_when_arcface_available(self):
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
        from core.perception.recognizer import _LazyMetricEngineProxy

        rec = _make_bare_recognizer()
        init_calls = []

        def _fake_arcface(owner):
            owner.arcface_classifier = object()

        def _fake_init(owner):
            init_calls.append(1)

        with mock.patch.object(
            SlotMetricMatcher, "_init_arcface_classifier", side_effect=_fake_arcface
        ), mock.patch.object(SlotMetricMatcher, "init_metric_engine", side_effect=_fake_init):
            rec._init_metric_engine()

        assert init_calls == []
        assert rec._metric_engine_deferred is True
        assert isinstance(rec.metric_engine, _LazyMetricEngineProxy)

    def test_init_eager_when_arcface_unavailable(self):
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        rec = _make_bare_recognizer()
        fake_engine = object()

        def _no_arcface(owner):
            owner.arcface_classifier = None

        def _fake_init(owner):
            owner.metric_engine = fake_engine

        with mock.patch.object(
            SlotMetricMatcher, "_init_arcface_classifier", side_effect=_no_arcface
        ), mock.patch.object(SlotMetricMatcher, "init_metric_engine", side_effect=_fake_init):
            rec._init_metric_engine()

        assert rec.metric_engine is fake_engine
        assert rec._metric_engine_deferred is False

    def test_plain_attribute_assignment_stays_compatible(self):
        rec = _make_bare_recognizer()
        rec.metric_engine = None
        assert rec.metric_engine is None
        assert rec._peek_metric_engine() is None
        fake = object()
        rec.metric_engine = fake
        assert rec.metric_engine is fake
        assert rec._peek_metric_engine() is fake

    def test_warmup_skips_deferred_metric_engine(self):
        rec = _make_bare_recognizer()
        rec._defer_metric_engine()
        rec.arcface_classifier = None
        rec._ensure_metric_engine = mock.Mock(side_effect=AssertionError("预热不得加载 DINOv2"))
        counts = rec.warmup_engines(runs=1)
        assert counts["metric"] == 0
        assert rec._warmed_up is True


# ---------------------------------------------------------------------
# 6. DeepMetricEngine.release：模型 / ORT 会话 / 特征缓存 / CUDA 缓存
# ---------------------------------------------------------------------
class TestDeepMetricEngineRelease:
    def test_release_clears_model_session_and_gallery(self):
        import deep_metric.metric_engine as metric_mod
        from deep_metric.metric_engine import DeepMetricEngine

        eng = DeepMetricEngine.__new__(DeepMetricEngine)
        eng.model = object()
        eng.ort_session = object()
        eng.backend = "dinov2_cuda:0"
        eng._ort_input_names = ("input",)
        eng.gallery = types.SimpleNamespace(features=np.zeros((2, 4), dtype=np.float32))
        eng._category_cache = {"a": 1}
        eng._category_centering = {"b": 2}
        eng._category_hnsw = {"c": 3}
        eng.last_provisional_labels = {0: "x"}
        eng.hnsw_indexer = mock.Mock()
        fake_torch = _fake_torch()
        gc_mock = mock.Mock()

        with mock.patch.object(metric_mod, "gc", gc_mock), mock.patch.object(
            metric_mod, "torch", fake_torch
        ):
            eng.release()

        assert eng.model is None
        assert eng.ort_session is None
        assert eng.backend is None
        assert eng.gallery is None
        assert eng._category_cache == {}
        assert eng._category_centering == {}
        assert eng._category_hnsw == {}
        assert eng.last_provisional_labels == {}
        eng.hnsw_indexer.reset.assert_called_once()
        assert gc_mock.collect.called
        assert fake_torch.cuda.empty_cache.called
        assert fake_torch.cuda.ipc_collect.called


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
