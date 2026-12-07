# -*- coding: utf-8 -*-
"""Targeted regression tests for security ACL, VRAM release, ORT provider config, thread/WGC lifecycle, and caches."""
from __future__ import annotations

import gc
import sys
import threading
import time
import types
import unittest
import weakref
from pathlib import Path

AUTOCHESS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AUTOCHESS_ROOT.parent
for _p in (str(AUTOCHESS_ROOT), str(REPO_ROOT), str(REPO_ROOT / "YOLO")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if sys.platform != "win32":
    import ctypes
    if not hasattr(ctypes, "windll"):
        class _DummyDll:
            def __getattr__(self, _name):
                return lambda *_a, **_k: 0
        class _DummyWindll:
            def __getattr__(self, _name):
                return _DummyDll()
        ctypes.windll = _DummyWindll()  # type: ignore[attr-defined]
    if not hasattr(ctypes, "WinDLL"):
        ctypes.WinDLL = lambda *_a, **_k: _DummyDll()  # type: ignore[attr-defined]


class SecurityAndResourceRegressionTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 一.1: api_server.py Windows state-file SDDL must grant current user SID, not OW
    # ------------------------------------------------------------------
    def test_state_file_sddl_grants_explicit_user_sid_instead_of_owner_rights(self):
        import api_server

        builder = getattr(api_server, "_build_state_file_sddl", None)
        self.assertIsNotNone(builder, "_build_state_file_sddl must exist")
        sid = "S-1-5-21-111111111-222222222-333333333-1001"
        sddl = builder(sid)
        self.assertIn(f"(A;;FA;;;{sid})", sddl)
        self.assertIn("(A;;FA;;;SY)", sddl)
        self.assertIn("(A;;FA;;;BA)", sddl)
        self.assertNotIn(";;;OW)", sddl, "OW fails under UAC split token when elevated app creates file owned by BA")
        with self.assertRaises(ValueError):
            builder("BAD_SID)(A;;FA;;;WD")

    # ------------------------------------------------------------------
    # 一.2 & 二.4: ArcFace DirectML empty_head disables mem_pattern & defaults use_iobinding=False
    # ------------------------------------------------------------------
    def test_arcface_dml_empty_head_mem_pattern_and_default_iobinding_false(self):
        import json
        import tempfile
        import numpy as np
        from deep_metric.arcface_onnx import ArcFaceSlotClassifier

        recorded_so = []

        class _FakeExecMode:
            ORT_SEQUENTIAL = "SEQ"

        class _FakeGraphOpt:
            ORT_ENABLE_ALL = "ALL"

        class _FakeSessionOptions:
            def __init__(self):
                self.intra_op_num_threads = 1
                self.inter_op_num_threads = 1
                self.graph_optimization_level = None
                self.enable_mem_pattern = True
                self.execution_mode = "PARALLEL"

        class _FakeNode:
            def __init__(self, name):
                self.name = name

        class _FakeSession:
            def __init__(self, path, so, providers=None):
                recorded_so.append((Path(path).name, so, list(providers or [])))
                self._providers = list(providers or [])

            def get_inputs(self):
                return [_FakeNode("input")]

            def get_outputs(self):
                return [_FakeNode("logits"), _FakeNode("emb")]

            def get_providers(self):
                return self._providers

            def io_binding(self):
                raise AssertionError("default forward should not allocate CPU-bound io_binding")

            def run(self, _outs, _feed):
                return [np.zeros((1, 2), dtype=np.float32), np.zeros((1, 4), dtype=np.float32)]

        fake_ort = types.SimpleNamespace(
            SessionOptions=_FakeSessionOptions,
            GraphOptimizationLevel=_FakeGraphOpt,
            ExecutionMode=_FakeExecMode,
            InferenceSession=_FakeSession,
        )

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            onnx_p = td / "arcface.onnx"
            empty_p = td / "empty_slot_head.onnx"
            meta_p = td / "meta.json"
            onnx_p.write_bytes(b"fake")
            empty_p.write_bytes(b"fake")
            meta_p.write_text(json.dumps({
                "input_size": [64, 64],
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
                "class_names": ["c0", "c1"],
                "class_display_names": ["C0", "C1"],
                "class_categories": ["characters", "characters"],
                "class_roster_ids": ["r0", "r1"],
                "category_slices": {"characters": [0, 2]},
                "embedding_dim": 4,
                "num_classes": 2,
                "empty_head_file": "empty_slot_head.onnx",
            }), encoding="utf-8")

            orig_ort = sys.modules.get("onnxruntime")
            sys.modules["onnxruntime"] = fake_ort  # type: ignore[assignment]
            try:
                clf = ArcFaceSlotClassifier(
                    onnx_path=onnx_p,
                    meta_path=meta_p,
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )
            finally:
                if orig_ort is not None:
                    sys.modules["onnxruntime"] = orig_ort
                else:
                    sys.modules.pop("onnxruntime", None)

        # 二.4: default use_iobinding must be False even on DML/CUDA
        self.assertFalse(clf.use_iobinding)
        # 一.2: empty_slot_head session must also disable enable_mem_pattern & set ORT_SEQUENTIAL on DML
        empty_entries = [entry for entry in recorded_so if entry[0] == "empty_slot_head.onnx"]
        self.assertEqual(len(empty_entries), 1, "empty_slot_head session was not initialized")
        _, empty_so, _ = empty_entries[0]
        self.assertFalse(empty_so.enable_mem_pattern, "empty_slot_head must disable enable_mem_pattern under DirectML")
        self.assertEqual(empty_so.execution_mode, "SEQ", "empty_slot_head must use ORT_SEQUENTIAL under DirectML")

    # ------------------------------------------------------------------
    # 二.1 & 三.3 (part 2): YoloRuntime.release drops local refs BEFORE _collect_gpu_memory & clears all 5 slot memos
    # ------------------------------------------------------------------
    def test_yolo_runtime_release_drops_locals_before_gc_and_clears_all_slot_memos(self):
        from core.perception._recognizer.yolo_runtime import YoloRuntime

        class _HeavyModel:
            pass

        model_obj = _HeavyModel()
        arc_obj = _HeavyModel()
        ocr_obj = _HeavyModel()
        refs = [weakref.ref(model_obj), weakref.ref(arc_obj), weakref.ref(ocr_obj)]

        owner = types.SimpleNamespace(
            yolo_model=model_obj,
            metric_engine=None,
            arcface_classifier=arc_obj,
            ocr_engine=ocr_obj,
            capturer=object(),
            _yolo_loaded_from_weights=True,
            _roi_ocr_memo={"a": 1},
            _slot_metric_memo={"b": 2},
            _slot_grid_memo={"c": 3},
            _slot_prior_memo={"d": 4},
            _slot_star_memo={"e": 5},
        )
        del model_obj, arc_obj, ocr_obj

        alive_inside_collect = {}
        orig_collect = YoloRuntime._collect_gpu_memory

        def _spy_collect():
            gc.collect()
            alive_inside_collect["count"] = sum(1 for r in refs if r() is not None)

        YoloRuntime._collect_gpu_memory = staticmethod(_spy_collect)  # type: ignore[method-assign]
        try:
            YoloRuntime.release(owner)
        finally:
            YoloRuntime._collect_gpu_memory = orig_collect  # type: ignore[method-assign]

        self.assertEqual(
            alive_inside_collect.get("count"),
            0,
            "YoloRuntime.release() still held local references to models when _collect_gpu_memory() ran",
        )
        for memo_name in ("_roi_ocr_memo", "_slot_metric_memo", "_slot_grid_memo", "_slot_prior_memo", "_slot_star_memo"):
            self.assertEqual(len(getattr(owner, memo_name)), 0, f"{memo_name} was not cleared on release()")

    # ------------------------------------------------------------------
    # 二.2: RapidOCREngine.release() + release_shared_ocr_engine() + no 2x VRAM peak on configure_runtime()
    # ------------------------------------------------------------------
    def test_rapid_ocr_release_and_no_double_vram_peak_on_switch(self):
        from rapid_ocr.ocr_engine import RapidOCREngine
        from core.perception import ocr_engine as ocr_facade

        self.assertTrue(hasattr(RapidOCREngine, "release"), "RapidOCREngine must implement release()")
        self.assertTrue(hasattr(ocr_facade, "release_shared_ocr_engine"), "ocr_engine facade must expose release_shared_ocr_engine()")

        eng = RapidOCREngine.__new__(RapidOCREngine)
        eng.use_cuda = False
        eng.use_dml = False
        eng.device = "cpu"
        eng.intra_op_num_threads = 2
        eng.ocr = object()
        eng._fingerprint_cache = {"k": "v"}

        # Check configure_runtime clears old self.ocr BEFORE building new one
        old_ocr_during_build = []
        eng._resolve_runtime_cuda = lambda device=None, use_cuda=None: (False, "cpu")
        eng._resolve_runtime_dml = lambda device=None, use_cuda=None, resolved_cuda=False: False

        def _fake_build():
            old_ocr_during_build.append(eng.ocr)
            return object()

        eng._build_rapid_ocr = _fake_build
        eng.configure_runtime(intra_op_num_threads=4)
        self.assertEqual(old_ocr_during_build, [None], "configure_runtime must release old self.ocr before building new session")

        # Check release() clears self.ocr and _fingerprint_cache
        eng._fingerprint_cache["x"] = "y"
        eng.release()
        self.assertIsNone(eng.ocr)
        self.assertEqual(len(eng._fingerprint_cache), 0)

        # Check release_shared_ocr_engine clears module global
        orig_global = ocr_facade._GLOBAL_OCR_ENGINE
        try:
            ocr_facade._GLOBAL_OCR_ENGINE = eng
            ocr_facade.release_shared_ocr_engine()
            self.assertIsNone(ocr_facade._GLOBAL_OCR_ENGINE)
        finally:
            ocr_facade._GLOBAL_OCR_ENGINE = orig_global

    # ------------------------------------------------------------------
    # 二.3: ort_providers CUDAExecutionProvider sets kSameAsRequested & HEURISTIC
    # ------------------------------------------------------------------
    def test_ort_providers_cuda_sets_arena_extend_strategy_and_heuristic(self):
        from core.infra import ort_providers as op

        orig_usable = op._is_cuda_ort_usable
        op._is_cuda_ort_usable = lambda available_providers=None: True  # type: ignore[assignment]
        try:
            provs_auto = op.select_ort_providers("cuda", available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            provs_dev1 = op.select_ort_providers("cuda:1", available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        finally:
            op._is_cuda_ort_usable = orig_usable  # type: ignore[assignment]

        for label, provs in (("cuda", provs_auto), ("cuda:1", provs_dev1)):
            first = provs[0]
            self.assertIsInstance(first, tuple, f"{label}: CUDAExecutionProvider must carry provider options dict")
            self.assertEqual(first[0], "CUDAExecutionProvider")
            opts = first[1]
            self.assertEqual(opts.get("arena_extend_strategy"), "kSameAsRequested")
            self.assertEqual(opts.get("cudnn_conv_algo_search"), "HEURISTIC")
        self.assertEqual(provs_dev1[0][1].get("device_id"), 1)

    # ------------------------------------------------------------------
    # 三.1: CurrencyWarGameRunner.stop() closes session_store so MatchSessionWriter thread exits
    # ------------------------------------------------------------------
    def test_runner_stop_closes_session_store_thread(self):
        import tempfile
        from core.state_machine._session.store import MatchSessionStore
        from core.state_machine.runner import CurrencyWarGameRunner

        with tempfile.TemporaryDirectory() as tmp:
            store = MatchSessionStore(session_dir=Path(tmp))
            store.update_context(stage="1-1")
            self.assertIsNotNone(store._writer_thread)
            self.assertTrue(store._writer_thread.is_alive())

            runner = CurrencyWarGameRunner.__new__(CurrencyWarGameRunner)
            runner._lifecycle_lock = threading.Lock()
            runner._running = False
            runner._stop_event = threading.Event()
            runner._pause_event = threading.Event()
            runner._thread = None
            runner._kill_switch_thread = None
            runner.capture_device = types.SimpleNamespace(stop=lambda: None)
            runner._owns_recognizer = False
            runner._recognizer = None
            runner.session_store = store
            runner.log = lambda *_a, **_k: None

            runner.stop()
            self.assertTrue(store._closed, "CurrencyWarGameRunner.stop() must close session_store")
            self.assertFalse(store._writer_thread.is_alive(), "MatchSessionWriter thread leaked after runner.stop()")

    # ------------------------------------------------------------------
    # 三.2 & 三.3 (part 1): capture single-frame idle auto-stop & triple-buffer direct cvtColor (no np.copyto)
    # ------------------------------------------------------------------
    def test_capture_single_idle_auto_stop_and_triple_buffer_single_copy(self):
        import numpy as np
        from core.infra import capture as cap_mod

        cap = cap_mod.StarRailCapture.__new__(cap_mod.StarRailCapture)
        cap._frame_lock = threading.Lock()
        cap._state_lock = threading.Lock()
        cap._frame_event = threading.Event()
        cap._latest_frame = None
        cap._deferred_raw_frame = None
        cap._deferred_converted_frame = None
        cap._triple_buffer = None
        cap._last_frame_ts = 0.0
        cap._last_consumed_ts = time.time()
        cap._last_publish_mono = 0.0
        cap._max_fps_override = None
        cap._fps_start_time = time.time()
        cap._fps_count = 0
        cap.current_fps = 0.0
        cap.is_running = True
        cap._session_reused_for_single = True
        cap._active_backend = cap_mod.CAPTURE_BACKEND_WGC
        cap._single_idle_timeout_s = 0.05
        cap.is_black_frame = lambda _f: False

        # 三.3: With triple_buffer_enabled, _publish_bgra_frame should NOT call np.copyto
        copyto_calls = []
        orig_copyto = np.copyto
        def _spy_copyto(*a, **k):
            copyto_calls.append(1)
            return orig_copyto(*a, **k)

        bgra = np.zeros((4, 6, 4), dtype=np.uint8)
        bgra[:, :, 0] = 77
        bgra[:, :, 3] = 255
        np.copyto = _spy_copyto  # type: ignore[assignment]
        try:
            cap._publish_bgra_frame(bgra)
        finally:
            np.copyto = orig_copyto  # type: ignore[assignment]

        self.assertEqual(copyto_calls, [], "_publish_bgra_frame did redundant np.copyto with triple_buffer enabled")
        self.assertIsNotNone(cap._triple_buffer)
        out, _ts = cap._triple_buffer.acquire_latest_consumer_frame(timeout=0.05, pin=False)
        self.assertIsNotNone(out)
        self.assertEqual(int(out[0, 0, 0]), 77)

        # 三.2: Single-frame reused WGC session must auto-stop when idle beyond timeout
        stopped = []
        cap.stop = lambda: stopped.append(True)
        cap._last_consumed_ts = time.time() - 10.0
        cap._last_publish_mono = 0.0
        cap._publish_bgra_frame(bgra)
        # Allow async stop helper (if spawned on a thread) a moment to fire
        deadline = time.time() + 0.5
        while not stopped and time.time() < deadline:
            time.sleep(0.01)
        self.assertTrue(stopped, "WGC _session_reused_for_single did not auto-stop after idle timeout")


    # ------------------------------------------------------------------
    # 二.1 (part 2): EngineService.shutdown() drops local `rec` ref BEFORE gc.collect()
    # ------------------------------------------------------------------
    def test_engine_service_shutdown_drops_rec_before_gc(self):
        try:
            from api.engine_service import EngineService
            shutdown_fn = EngineService.shutdown
        except Exception:
            import ast
            tree = ast.parse((AUTOCHESS_ROOT / "api" / "engine_service.py").read_text(encoding="utf-8"))
            cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EngineService")
            fn_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "shutdown")
            ns = {"gc": gc}
            exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "engine_service.py", "exec"), ns)
            shutdown_fn = ns["shutdown"]
            class EngineService:
                shutdown = shutdown_fn

        class _FakeRec:
            pass

        rec_obj = _FakeRec()
        ref = weakref.ref(rec_obj)
        svc = EngineService.__new__(EngineService)
        svc._lock = threading.Lock()
        svc._engine_state = "idle"
        svc._runner = None
        svc._recognizer = rec_obj
        svc._release_recognizer = lambda _r: None
        svc._drop_readonly_policy_engine_cache = lambda: None
        del rec_obj

        alive_inside_gc = {}
        orig_gc = gc.collect

        def _spy_gc(*a, **k):
            res = orig_gc(*a, **k)
            alive_inside_gc["alive"] = ref() is not None
            return res

        gc.collect = _spy_gc  # type: ignore[assignment]
        try:
            svc.shutdown()
        finally:
            gc.collect = orig_gc  # type: ignore[assignment]

        self.assertFalse(alive_inside_gc.get("alive"), "EngineService.shutdown() still held local `rec` when gc.collect() ran")

    # ------------------------------------------------------------------
    # 二次启停回归 1: ocr_guards 不保留已 release 的僵尸实例 + RapidOCREngine 懒恢复
    # ------------------------------------------------------------------
    def test_ocr_guards_and_rapid_ocr_survive_release_restart(self):
        import numpy as np
        from rapid_ocr.ocr_engine import RapidOCREngine
        from core.perception import ocr_engine as ocr_facade
        from core.state_machine.subtasks import ocr_guards

        # RapidOCREngine._infer_prepared_roi must lazily rebuild self.ocr if None
        eng = RapidOCREngine.__new__(RapidOCREngine)
        eng.ocr = None
        eng.text_score_thresh = 0.5
        rebuilt = []
        def _fake_build():
            rebuilt.append(True)
            return lambda _roi, **_kw: ([[[[0, 0], [10, 0], [10, 10], [0, 10]], "确认", 0.99]], 1.0)
        eng._build_rapid_ocr = _fake_build
        text, score = eng._infer_prepared_roi(np.zeros((16, 16, 3), dtype=np.uint8), skip_det=True)
        self.assertTrue(rebuilt, "RapidOCREngine must lazily rebuild self.ocr when None")
        self.assertEqual(text, "确认")
        self.assertGreater(score, 0.9)

        # ocr_guards._get_subtask_ocr_engine must not return a released stale instance with ocr=None
        orig_shared = ocr_facade._GLOBAL_OCR_ENGINE
        orig_get = ocr_facade.get_shared_ocr_engine
        try:
            first = types.SimpleNamespace(ocr=object())
            second = types.SimpleNamespace(ocr=object())
            state = {"cur": first}
            ocr_facade.get_shared_ocr_engine = lambda: state["cur"]  # type: ignore[assignment]
            got1 = ocr_guards._get_subtask_ocr_engine()
            self.assertIs(got1, first)
            # Simulate release_shared_ocr_engine() -> first.ocr = None, then restart -> second
            first.ocr = None
            state["cur"] = second
            got2 = ocr_guards._get_subtask_ocr_engine()
            self.assertIs(got2, second, "ocr_guards returned stale released instance with ocr=None")
        finally:
            ocr_facade._GLOBAL_OCR_ENGINE = orig_shared
            ocr_facade.get_shared_ocr_engine = orig_get  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # 二次启停回归 2: capture.start() 清 _session_reused_for_single + 三缓冲限帧/降频判空
    # ------------------------------------------------------------------
    def test_capture_start_clears_single_reuse_and_triple_buffer_throttle_works(self):
        import numpy as np
        from core.infra import capture as cap_mod

        cap = cap_mod.StarRailCapture.__new__(cap_mod.StarRailCapture)
        cap._state_lock = threading.Lock()
        cap._frame_lock = threading.Lock()
        cap._frame_event = threading.Event()
        cap.is_running = True
        cap._session_reused_for_single = True
        cap._latest_frame = None
        cap._deferred_raw_frame = None
        cap._deferred_converted_frame = None
        cap._triple_buffer = None
        cap._last_frame_ts = 0.0
        cap._last_consumed_ts = time.time()
        cap._last_publish_mono = 0.0
        cap._max_fps_override = 1.0  # 1 FPS throttle
        cap._fps_start_time = time.time()
        cap._fps_count = 0
        cap.current_fps = 0.0
        cap.is_black_frame = lambda _f: False

        # start() while already running must clear _session_reused_for_single
        self.assertTrue(cap.start())
        self.assertFalse(cap._session_reused_for_single, "start() must clear _session_reused_for_single when already running")

        # Publish first frame into triple buffer -> _latest_frame stays None, _has_published_frame() is True
        bgra = np.zeros((4, 6, 4), dtype=np.uint8)
        bgra[:, :, 0] = 11
        cap._publish_bgra_frame(bgra)
        self.assertTrue(cap._has_published_frame())

        # Second frame immediately after must be throttled by _max_fps_override (1.0 FPS) even when _latest_frame is None
        bgra2 = np.zeros((4, 6, 4), dtype=np.uint8)
        bgra2[:, :, 0] = 99
        cap._publish_bgra_frame(bgra2)
        out, _ts = cap._triple_buffer.acquire_latest_consumer_frame(timeout=0.05, pin=False)
        self.assertEqual(int(out[0, 0, 0]), 11, "_max_fps_override failed to throttle under triple_buffer")

    # ------------------------------------------------------------------
    # 小隐患 1 & 2: ort_providers 导入 Dict + runner stop 后再次 start 重建 session_store
    # ------------------------------------------------------------------
    def test_ort_providers_has_dict_import_and_runner_reopens_closed_store(self):
        import tempfile
        from core.infra import ort_providers
        from core.state_machine._session.store import MatchSessionStore
        from core.state_machine.runner import CurrencyWarGameRunner

        self.assertTrue(hasattr(ort_providers, "Dict"), "ort_providers must import Dict from typing")

        with tempfile.TemporaryDirectory() as tmp:
            store = MatchSessionStore(session_dir=Path(tmp))
            store.close()
            self.assertTrue(store._closed)

            runner = CurrencyWarGameRunner.__new__(CurrencyWarGameRunner)
            runner._lifecycle_lock = threading.Lock()
            runner._running = False
            runner._paused = False
            runner._stop_event = threading.Event()
            runner._pause_event = threading.Event()
            runner._thread = None
            runner._kill_switch_thread = None
            runner.dry_run = True
            runner.auto_restore_session = False
            runner.executor = None
            runner.capture_device = types.SimpleNamespace(start=lambda: True, stop=lambda: None)
            runner._owns_recognizer = False
            runner._recognizer = None
            runner.session_store = store
            runner.log = lambda *_a, **_k: None
            runner._run_loop = lambda: None

            runner.start()
            try:
                self.assertFalse(runner.session_store._closed, "runner.start() must reopen/rebuild closed session_store")
            finally:
                runner.stop()

    # ------------------------------------------------------------------
    # 无争议缺陷回归: 自定义令牌头空 Content-Type POST 放行 + progress_watchdog num_pop/商店误检防护 + 动作重置槽位时序锁
    # ------------------------------------------------------------------
    def test_custom_auth_header_empty_post_allowed_and_watchdog_num_pop_fix(self):
        import ast
        from typing import Any, Optional, Tuple
        from core.infra.local_auth import is_allowed_host, is_allowed_origin, is_csrf_simple_post, verify_bearer_token
        from core.state_machine._runner import progress_watchdog as pw

        # 1. server.py _security_violation: POST with X-CW-Token & empty Content-Type from allowed Origin must pass (no 403)
        srv_src = (AUTOCHESS_ROOT / "api" / "server.py").read_text(encoding="utf-8")
        ns = {
            "Any": Any, "Optional": Optional, "Tuple": Tuple,
            "is_allowed_host": is_allowed_host, "is_allowed_origin": is_allowed_origin,
            "is_csrf_simple_post": is_csrf_simple_post, "verify_bearer_token": verify_bearer_token,
            "ERR_FORBIDDEN_HOST": "forbidden_host", "ERR_FORBIDDEN_ORIGIN": "forbidden_origin",
            "ERR_UNAUTHORIZED": "unauthorized", "STUDIO_COOKIE_NAME": "cw_session_token",
        }
        tree = ast.parse(srv_src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_security_violation":
                exec(compile(ast.Module(body=[node], type_ignores=[]), "server.py", "exec"), ns)
        sv = ns["_security_violation"]
        tok = "b" * 64
        # Bodyless POST with X-CW-Token from Tauri origin -> allowed
        self.assertIsNone(
            sv({"host": "127.0.0.1:18765", "origin": "http://tauri.localhost", "x-cw-token": tok}, {}, tok, check_csrf=True, method="POST")
        )
        # Bodyless POST WITHOUT custom auth header from browser origin -> still blocked (403 CSRF)
        self.assertEqual(
            sv({"host": "127.0.0.1:18765", "origin": "http://tauri.localhost"}, {}, tok, check_csrf=True, method="POST", cookies={"cw_session_token": tok})[0],
            403,
        )

        # 2. progress_watchdog uses num_pop (not num_population) and ignores btn_auto_battle on shop screen
        self.assertIn("num_pop", pw._RESOURCE_HUD_CLASSES)
        self.assertNotIn("num_population", pw._RESOURCE_HUD_CLASSES)
        sig_shop = pw.compute_frame_signature(
            None,
            detections=[
                {"class_name": "btn_auto_battle"},
                {"class_name": "slot_shop"},
                {"class_name": "slot_shop"},
                {"class_name": "btn_refresh"},
            ],
        )
        self.assertFalse(sig_shop.has_auto_battle, "false-positive btn_auto_battle on shop screen must not mark has_auto_battle")

    # ------------------------------------------------------------------
    # 实机空间先验 + 状态裁决脆弱规则 + 时序首帧低置信过滤
    # ------------------------------------------------------------------
    def test_spatial_prior_filters_center_auto_battle_and_keeps_skill_bar(self):
        from core.perception._recognizer.yolo_runtime import sanitize_spatial_prior_boxes

        fw, fh = 1920, 1080
        # Real bottom-right Q/E skill UI (like image_34d3c9.png) must be kept at full confidence
        q_skill = (10, 0.91, (1540, 830, 1730, 1015), "btn_auto_battle")
        e_skill = (10, 0.88, (1750, 790, 1865, 910), "btn_auto_battle")
        # False-positive btn_auto_battle in center of strategy/shop screen must be dropped
        center_fp = (10, 0.85, (860, 460, 1020, 600), "btn_auto_battle")
        kept = sanitize_spatial_prior_boxes([q_skill, e_skill, center_fp], fw, fh)
        self.assertEqual(len(kept), 2)
        self.assertEqual([b[2] for b in kept], [q_skill[2], e_skill[2]])

    def test_state_rules_shop_resilience_modal_guard_and_temporal_low_conf(self):
        from core.perception._recognizer.slot_temporal_tracker import SlotTemporalTracker
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine._scorer.state_rules import StateEvalContext, evaluate_state_from_table
        from core.state_machine._scorer.types import FeatureWeightConfig, ScorerResult

        def _make_ec(dets, *, extra=None, ocr_tokens=None):
            ctx = PerceptionContext(detections=dets, extra_info=dict(extra or {}))
            if ocr_tokens: ctx.ocr_tokens = list(ocr_tokens)
            counts = {}
            for d in dets:
                cn = d.get("class_name", "")
                counts[cn] = counts.get(cn, 0) + 1
            shop_c = counts.get("slot_shop", 0)
            return StateEvalContext(
                ctx=ctx, extra=ctx.extra_info, counts=counts, shop_count=shop_c, raw_shop_count=shop_c,
                has_valid_shop=shop_c > 0, weights=None, w_cfg=FeatureWeightConfig(),
                zero_res=ScorerResult.make(0.0),
                is_valid_shop_card_fn=lambda *_a, **_k: True, stage_schedule_loader=lambda: {},
            )

        # 1. Shop with 3 bench slots (1-2 occluded) + buy_exp + 4 shop cards + 1 refresh still scores SHOP_DECISION
        shop_dets = (
            [{"class_name": "slot_bench"} for _ in range(3)]
            + [{"class_name": "slot_shop", "box": [100 + i * 200, 100, 260 + i * 200, 300]} for i in range(4)]
            + [{"class_name": "btn_buy_exp"}, {"class_name": "btn_refresh"}, {"class_name": "btn_battle"}, {"class_name": "num_gold"}]
        )
        self.assertGreater(evaluate_state_from_table(StateID.SHOP_DECISION, _make_ec(shop_dets)), 0.90)

        # 2. Normal shop with 1 missed btn_refresh (ref_c=0, NO confirm/modal signal) must NOT hijack into SPECIAL_MULTI_SELECT
        missed_ref_dets = [d for d in shop_dets if d["class_name"] != "btn_refresh"]
        self.assertEqual(evaluate_state_from_table(StateID.SPECIAL_MULTI_SELECT, _make_ec(missed_ref_dets)), 0.0)

        # 3. 5-card shop with 3 bench slots + refresh/gold must NOT hijack into SUPPLY
        shop5_dets = shop_dets + [{"class_name": "slot_shop", "box": [1000, 100, 1160, 300]}]
        self.assertEqual(evaluate_state_from_table(StateID.SUPPLY, _make_ec(shop5_dets)), 0.0)

        # 4. Strategy select with 0 refreshes left + "投资策略" OCR beats ENV_SELECT
        strat_dets = [{"class_name": "slot_shop", "box": [200 + i * 350, 250, 480 + i * 350, 700]} for i in range(3)]
        ec_strat = _make_ec(strat_dets, ocr_tokens=[{"text": "选择投资策略"}])
        self.assertEqual(evaluate_state_from_table(StateID.ENV_SELECT, ec_strat), 0.0)
        self.assertGreater(evaluate_state_from_table(StateID.STRATEGY_SELECT, ec_strat), 0.95)

        # 5. SlotTemporalTracker must not first-lock an explicit low-confidence ghost frame
        tracker = SlotTemporalTracker()
        dec = tracker.observe(("bench", 0, 0), "白厄", similarity=0.30, ts=1.0)
        self.assertEqual(dec["reason"], "low_conf_unlocked")
        self.assertFalse(dec["locked"])

    # ------------------------------------------------------------------
    # P0 #1 & P0 #3 回归: 预览按需渲染节流 + cw_sim 小批量不清空已有先验 & 热启动基模加载
    # ------------------------------------------------------------------
    def test_runner_preview_throttled_by_subscribers_and_fast_probe_not_blocked(self):
        from core.state_machine.runner import CurrencyWarGameRunner

        runner = CurrencyWarGameRunner.__new__(CurrencyWarGameRunner)
        runner._has_preview_listener = True
        sub_state = {"active": False}
        runner._has_preview_subscribers = lambda: sub_state["active"]
        runner._preview_min_interval_s = 0.5
        runner._last_preview_render_ts = 0.0

        # No active WS subscriber -> skip expensive annotation rendering
        self.assertFalse(runner._should_render_preview())
        # Active WS subscriber -> first call renders, immediate second call is throttled
        sub_state["active"] = True
        self.assertTrue(runner._should_render_preview())
        self.assertFalse(runner._should_render_preview())

        # Verify use_combat_fast_probe in runner.py no longer blocks on `not self._has_preview_listener`
        rn_src = (AUTOCHESS_ROOT / "core" / "state_machine" / "runner.py").read_text(encoding="utf-8")
        self.assertNotIn("and not self._has_preview_listener", rn_src)

    def test_cw_sim_fit_preserves_modal_prior_on_small_batch_and_loads_init_prior(self):
        from cw_sim.self_iterate import fit_model_from_episodes, load_initial_prior
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, SimEnvironment
        from cw_sim.agents import HeuristicSelfPlayAgent

        bundle = load_sim_data()
        env = SimEnvironment(bundle, SimConfig(difficulty="standard", seed=123))
        agent = HeuristicSelfPlayAgent()
        summary = env.run_episode(agent)

        prev = {
            "role_bias": {"白厄": 5.0},
            "bond_bias": {},
            "synergy_bias": {},
            "combo_bias": {"白厄+遐蝶": 6.0},
            "env_bias": {"黄金时刻": 4.2},
            "strategy_bias": {"长期投资": 3.5},
            "halo_bias": {"主C光环": 2.8},
            "env_bond_bias": {},
            "bond_strategy_bias": {},
            "bond_halo_bias": {},
            "affix_bond_bias": {},
            "affix_role_bias": {},
        }
        # 1 episode < MODAL_MIN_TOTAL_SAMPLES must preserve prev modal priors, NOT wipe them to {}
        fitted = fit_model_from_episodes([summary], prev_model=prev, bundle=bundle)
        self.assertEqual(fitted["env_bias"], prev["env_bias"])
        self.assertEqual(fitted["strategy_bias"], prev["strategy_bias"])
        self.assertEqual(fitted["halo_bias"], prev["halo_bias"])

        # load_initial_prior(True) loads tracked self_play_prior.json + modal_synergy_prior.json
        dna, model, intensity = load_initial_prior(True)
        self.assertIsInstance(dna, dict)
        self.assertTrue(len(model.get("role_bias") or {}) > 0)
        self.assertTrue(len(model.get("env_bias") or {}) > 0 or len(model.get("strategy_bias") or {}) > 0)



class TestPluginAndAgentBridgeAuditFixes(unittest.TestCase):
    """Targeted regression tests for the 6 plugin & Agent-Bridge audit findings."""

    def test_kb_index_and_full_paginated_ssot_queries(self):
        from core.agent_bridge.runtime import CurrencyWarsBridge

        bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
        try:
            # 1) KB index TOC is lightweight (< 2500 chars) and lists all 14 sections
            kb_idx = bridge.query("kb", name="index")
            self.assertTrue(kb_idx.get("ok"))
            self.assertEqual(kb_idx.get("section"), "index")
            self.assertGreaterEqual(len(kb_idx.get("sections") or []), 14)

            # 2) strategy pagination reaches past old 200 cap (304 total)
            s_page1 = bridge.query("strategy", limit=150, offset=0)
            s_page2 = bridge.query("strategy", limit=200, offset=150)
            self.assertTrue(s_page1.get("ok") and s_page2.get("ok"))
            self.assertGreater(s_page1["total"], 200)
            self.assertEqual(len(s_page1["strategies"]), 150)
            self.assertTrue(s_page1["has_more"])
            self.assertEqual(len(s_page1["strategies"]) + len(s_page2["strategies"]), s_page1["total"])
            self.assertFalse(s_page2["has_more"])

            # 3) special_rules reads tea_break by_option and returns full key/value items even when q is empty
            sr = bridge.query("special_rules", name="", limit=50, offset=0)
            self.assertTrue(sr.get("ok"))
            tb = sr["weights"]["tea_break"]
            self.assertIn("by_option", tb)
            self.assertGreater(tb["by_option"]["total"], 0)
            self.assertIsInstance(tb["by_option"]["items"], list)
            self.assertIn("value", tb["by_option"]["items"][0])
            cg = sr["weights"]["chimera_garden"]["by_name"]
            self.assertIn("items", cg)
            self.assertNotIn("sample_keys", cg)

            # 4) item & recipe empty-name list modes support pagination
            items_p = bridge.query("item", name="", limit=15, offset=5)
            self.assertTrue(items_p.get("ok"))
            self.assertEqual(items_p["offset"], 5)
            self.assertEqual(len(items_p["items"]), 15)
            self.assertGreater(items_p["total"], 20)

            recipes_p = bridge.query("recipe", name="", limit=10, offset=5)
            self.assertTrue(recipes_p.get("ok"))
            self.assertEqual(recipes_p["offset"], 5)
            self.assertEqual(len(recipes_p["recipes"]), 10)

            # 5) prior kind returns all distilled tables including combo_bias & 5 modal cross tables
            pr = bridge.query("prior", limit=10, offset=0)
            self.assertTrue(pr.get("ok"))
            self.assertGreater(pr["self_play"]["role_bias"]["total"], 0)
            self.assertIn("combo_bias", pr["self_play"])
            self.assertGreater(pr["modal_synergy"]["strategy_bias"]["total"], 0)
            for mk in ("env_bond_bias", "bond_strategy_bias", "bond_halo_bias", "affix_bond_bias", "affix_role_bias"):
                self.assertIn(mk, pr["modal_synergy"])

            # 6) wiki rows inside strategy/environment advance with offset
            w1 = bridge.query("strategy", limit=3, offset=0).get("wiki") or []
            w2 = bridge.query("strategy", limit=3, offset=3).get("wiki") or []
            if len(w1) == 3 and len(w2) > 0:
                self.assertNotEqual(w1[0]["title"], w2[0]["title"])
        finally:
            bridge.close()

    def test_agent_observe_blocked_when_native_engine_running(self):
        import importlib.util
        from types import SimpleNamespace
        try:
            from api.routers.agent import AgentBridgeService
        except ImportError:
            spec = importlib.util.spec_from_file_location(
                "agent_router_direct",
                Path(__file__).resolve().parents[1] / "api" / "routers" / "agent.py",
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            AgentBridgeService = mod.AgentBridgeService

        fake_es = SimpleNamespace(_engine_state="running")
        svc = AgentBridgeService(engine_service=fake_es, persist_feed=False)
        res = svc.observe({})
        self.assertFalse(res.get("ok"))
        self.assertEqual(res.get("reason"), "native_engine_running")
        res_wait = svc.act({"action": "wait_until", "params": {"until": "ready"}})
        self.assertFalse(res_wait.get("ok"))
        self.assertEqual(res_wait.get("reason"), "native_engine_running")
        res_cap = svc.coach({"command": "capture_milestone", "params": {"tag": "check"}})
        self.assertFalse(res_cap.get("ok"))
        self.assertEqual(res_cap.get("reason"), "native_engine_running")

    def test_dsh_plugin_hygiene_and_contract_sync(self):
        import json

        repo_root = Path(__file__).resolve().parents[2]
        index_js = (repo_root / "cli_plugin" / "dsh" / "index.js").read_text(encoding="utf-8")
        # Zero passive session scraping / turn-stopping overreach
        self.assertNotIn("agent/turn-stopping", index_js)
        self.assertNotIn("mirrorSessionOutputToOverlay", index_js)
        self.assertNotIn("session.eventAt", index_js)
        # Legacy daemon gated behind explicit env flag
        self.assertIn("CW_ALLOW_LEGACY_DAEMON", index_js)
        # Release command & prior query & offset exposed
        self.assertIn("'release'", index_js)
        self.assertIn('"prior"', index_js)
        self.assertIn("offset:", index_js)
        # No residual VLM wording in index.js
        self.assertNotIn("read by VLM", index_js)

        # No hardcoded author paths in docs/bridge
        for rel in ("cli_plugin/dsh/SKILL.md", "cli_plugin/README.md", "cli_plugin/bridge.py"):
            txt = (repo_root / rel).read_text(encoding="utf-8")
            self.assertNotIn("A:\\StarRailAutoChess", txt, rel)
            self.assertNotIn("A:/StarRailAutoChess", txt, rel)
            self.assertNotIn("33867.LING", txt, rel)

        # Zero stale "17 类" count in SKILL.md
        skill_md = (repo_root / "cli_plugin" / "dsh" / "SKILL.md").read_text(encoding="utf-8")
        self.assertNotIn("17 类", skill_md)

        # Contract parity & schema object check
        contract = json.loads((repo_root / "contract" / "cw-bridge.v1.json").read_text(encoding="utf-8"))
        self.assertIn("/api/v1/agent/release", contract["unified_backend"]["endpoints"])
        self.assertEqual(contract["query_kinds"]["count"], 19)
        self.assertIn("playbook", contract["query_kinds"]["http_kinds"])
        self.assertIn("prior", contract["query_kinds"]["http_kinds"])
        self.assertEqual(len(contract["query_kinds"]["kinds"]), 19)
        for entry in contract["query_kinds"]["kinds"]:
            self.assertIsInstance(entry, dict)
            self.assertIn("kind", entry)
            self.assertIn("params", entry)
            self.assertIn("summary", entry)
        prior_entry = next(e for e in contract["query_kinds"]["kinds"] if e["kind"] == "prior")
        self.assertIn("offset", prior_entry["params"])

        # Project-level MCP & AGENTS.md files exist and point to cli_plugin/mcp/server.mjs
        mcp_cfg = json.loads((repo_root / ".mcp.json").read_text(encoding="utf-8"))
        cw_mcp = mcp_cfg["mcpServers"]["currency-wars"]
        self.assertEqual(cw_mcp["command"], "node")
        self.assertIn("cli_plugin/mcp/server.mjs", cw_mcp["args"])
        self.assertTrue((repo_root / "cli_plugin" / "mcp" / "server.mjs").is_file())
        self.assertTrue((repo_root / "cli_plugin" / "install_agent_plugins.mjs").is_file())
        self.assertTrue((repo_root / "AGENTS.md").is_file())
        self.assertIn("target_matches", index_js)
        self.assertIn("match_quota_reached", contract.get("error_codes", {}))
        for code, meta in contract["error_codes"].items():
            self.assertIsInstance(meta, dict, f"error_codes.{code} must be an object")
            for req_key in ("http", "retryable", "summary"):
                self.assertIn(req_key, meta, f"error_codes.{code} missing {req_key}")

class TestAudit6903230SweepFixes(unittest.TestCase):
    """Targeted regression tests for the 6903230 full-repo bug sweep."""

    def test_p0_6_triple_buffer_pin_owner_and_double_consumer(self):
        import numpy as np
        from core.infra.high_performance_capture import LockFreeTripleBuffer

        tb = LockFreeTripleBuffer((4, 4, 3))
        frame1 = np.full((4, 4, 3), 7, dtype=np.uint8)
        buf = tb.get_producer_buffer()
        buf[:] = frame1
        tb.publish_producer_buffer(1.0)
        f, ts = tb.acquire_latest_consumer_frame(timeout=0.05, pin=True)
        self.assertIsNotNone(f)
        self.assertEqual(int(f[0, 0, 0]), 7)
        # Non-owner thread must NOT release pin
        def _evil_release():
            tb.release_consumer_pin()
        t = threading.Thread(target=_evil_release)
        t.start(); t.join()
        self.assertTrue(tb._consumer_pinned)
        tb.release_consumer_pin()
        self.assertFalse(tb._consumer_pinned)

    def test_p0_8_interactive_ui_classes_include_tea_break_and_confirm(self):
        from core.state_machine.runner import _INTERACTIVE_UI_CLASSES
        for cls_name in ("slot_partner", "btn_confirm", "btn_buy_exp"):
            self.assertIn(cls_name, _INTERACTIVE_UI_CLASSES)

    def test_p0_11_wrench_skips_when_main_carry_not_on_board(self):
        from core.decision.equipment_reforge_engine import EquipmentReforgeEngine, ReforgeActionType
        eng = EquipmentReforgeEngine()
        dec = eng.plan_reforge_and_detachment(
            field_units=[{"role_name": "佩拉", "slot_id": 0, "equipped_items": ["反重力皮靴"]}],
            bag_items=[{"item_name": "拆装扳手", "slot_id": 0}],
            main_carry_name="阿格莱雅",
            desired_completed_items=["反重力皮靴"],
            round_num=3,
        )
        self.assertEqual(dec.action_type, ReforgeActionType.NONE)

    def test_p0_12_and_p0_13_board_ledger_swap_and_item_reclaim(self):
        from core.decision.board_ledger import BoardLedger, BenchSlotState, FieldSlotState
        ledger = BoardLedger()
        ledger.bench_slots.append(BenchSlotState(slot_id=10, center=(100, 900), is_occupied=True, role_name="星期日", star=1, equipped_items=["永动机"]))
        ledger.field_slots.append(FieldSlotState(slot_id=1, center=(500, 500), is_occupied=True, role_name="佩拉", star=2, equipped_items=["反重力皮靴"]))
        # Miss target must NOT vacate bench
        ok_miss = ledger.record_deploy(from_pos=(100, 900), to_pos=(9999, 9999), role_name="星期日", is_replacement=True)
        self.assertFalse(ok_miss)
        self.assertTrue(ledger.bench_slots[0].is_occupied)
        # Hit replacement must swap bench <-> field including items
        ok_swap = ledger.record_deploy(from_pos=(100, 900), to_pos=(500, 500), role_name="星期日", is_replacement=True)
        self.assertTrue(ok_swap)
        self.assertEqual(ledger.field_slots[0].role_name, "星期日")
        self.assertEqual(ledger.field_slots[0].equipped_items, ["永动机"])
        self.assertEqual(ledger.bench_slots[0].role_name, "佩拉")
        self.assertEqual(ledger.bench_slots[0].equipped_items, ["反重力皮靴"])

    def test_p2_1_czbs_yjl_default_not_ignored_and_aha_variants_synced(self):
        from core.settings import CZBS_TOOL_TOKENS, GLOBAL_SETTINGS, YJL_TOOL_TOKENS
        from core.settings_adapter import SettingsAdapter
        # Cold-start defaults: czbs=True, yjl=True => not in ignored_tool_items
        for tok in CZBS_TOOL_TOKENS | YJL_TOOL_TOKENS:
            self.assertNotIn(tok, GLOBAL_SETTINGS.equipment.ignored_tool_items)
        adapter = SettingsAdapter(GLOBAL_SETTINGS)
        try:
            adapter.update_setting("season", "czbs", False)
            self.assertIn("阿哈·拆装扳手", GLOBAL_SETTINGS.equipment.ignored_tool_items)
            adapter.update_setting("season", "yjl", False)
            self.assertIn("阿哈·冶金炉", GLOBAL_SETTINGS.equipment.ignored_tool_items)
        finally:
            adapter.update_setting("season", "czbs", True)
            adapter.update_setting("season", "yjl", True)
        self.assertNotIn("阿哈·拆装扳手", GLOBAL_SETTINGS.equipment.ignored_tool_items)
        self.assertNotIn("阿哈·冶金炉", GLOBAL_SETTINGS.equipment.ignored_tool_items)

    def test_p1_26_bid_scheduler_allows_tiebreak_and_preemption(self):
        from core.decision.mechanics.bid_scheduler import ActionBid, BidScheduler
        sched = BidScheduler()
        sched.register_tier("t10_a", 10, lambda _ctx: ActionBid(action_type="a", tier=10, priority_tiebreaker=5))
        sched.register_tier("t10_b", 10, lambda _ctx: ActionBid(action_type="b", tier=10, priority_tiebreaker=1))
        sched.register_tier("t20_preempt", 20, lambda _ctx: ActionBid(action_type="c", tier=5, priority_tiebreaker=0))
        best = sched.evaluate({})
        self.assertIsNotNone(best)
        self.assertEqual(best.action_type, "c")


    def test_mcp_server_and_installer_edge_cases(self):
        import shutil
        import subprocess
        import tempfile

        if not shutil.which("node"):
            self.skipTest("node not available")
        # 1) install_agent_plugins.mjs must return exitCode != 0 and ok: false on invalid target
        res = subprocess.run(
            ["node", str(REPO_ROOT / "cli_plugin" / "install_agent_plugins.mjs"), "--targets", "unknown_platform_xyz"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(res.returncode, 0)
        import json
        payload = json.loads(res.stdout)
        self.assertFalse(payload.get("ok", True))

        # 2) MCP server launched via path containing spaces + CJK must NOT silently exit with rc=0
        with tempfile.TemporaryDirectory(prefix="cw test 中文 ") as tmp:
            link_path = Path(tmp) / "repo link"
            link_path.symlink_to(REPO_ROOT, target_is_directory=True)
            srv = link_path / "cli_plugin" / "mcp" / "server.mjs"
            req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}}) + "\n"
            res2 = subprocess.run(["node", str(srv)], input=req, capture_output=True, text=True, timeout=15)
            self.assertEqual(res2.returncode, 0)
            self.assertTrue(res2.stdout.strip(), "MCP server must reply on stdio even when path has spaces/CJK/symlinks")
            reply = json.loads(res2.stdout.strip().splitlines()[0])
            self.assertEqual(reply.get("id"), 1)
            self.assertIn("result", reply)

    def test_unknown_never_presses_esc_fallback(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from core.state_machine._runner.guards import RunnerGuardMonitor

        clock = [100.0]
        executor = MagicMock()
        executor.is_fused = False
        runner = SimpleNamespace(
            executor=executor,
            board_ledger=None,
            _unknown_since_ts=None,
            _last_unknown_snap_ts=0.0,
            _last_combat_activity_ts=0.0,
            _last_combat_unknown_log_ts=0.0,
            log=MagicMock(),
        )

        with patch("core.state_machine._runner.guards.time.monotonic", side_effect=lambda: clock[0]):
            RunnerGuardMonitor.check_unknown_timeout_snapshot(runner, None, "unknown", has_detections=True)
            executor.press_esc.assert_not_called()

            # Even well past 12s with detections present, ESC must NEVER be pressed
            clock[0] = 115.0
            RunnerGuardMonitor.check_unknown_timeout_snapshot(runner, None, "unknown", has_detections=True)
            executor.press_esc.assert_not_called()

            # Non-unknown state resets timer
            RunnerGuardMonitor.check_unknown_timeout_snapshot(runner, None, "shop_decision", has_detections=True)
            self.assertIsNone(runner._unknown_since_ts)

    def test_special_multi_select_ocr_fallback_without_confirm_or_battle(self):
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.scorer import MultiModalScorer

        base_dets = [
            {"class_name": "slot_shop", "box": [300 + i * 260, 180, 520 + i * 260, 420], "conf": 0.96, "similarity": 0.15, "ocr": {"raw_text": name}}
            for i, name in enumerate(("折叠小刀", "光能电池", "生命之花", "幸运星"))
        ] + [
            {"class_name": "slot_bench", "box": [220 + i * 100, 820, 310 + i * 100, 950], "conf": 0.95}
            for i in range(6)
        ] + [
            {"class_name": "slot_front", "box": [400 + i * 120, 560, 500 + i * 120, 700], "conf": 0.95}
            for i in range(4)
        ] + [
            {"class_name": "btn_buy_exp", "box": [120, 820, 210, 950], "conf": 0.98},
            {"class_name": "num_gold", "box": [1550, 820, 1680, 950], "conf": 0.98},
        ]

        # Case 1: btn_battle says "选择主角" (not confirm), ref_c == 0
        dets_with_bg_battle = base_dets + [{"class_name": "btn_battle", "box": [1680, 700, 1900, 800], "conf": 0.95, "ocr": {"raw_text": "选择主角"}}]
        ctx1 = PerceptionContext(frame=None, detections=dets_with_bg_battle, all_ocr_text="简易武装箱 请选择1个 折叠小刀 光能电池 生命之花 幸运星 选择主角")
        res1 = MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx1)
        self.assertGreaterEqual(float(res1), 0.95)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, ctx1)), 0.0)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, ctx1)), 0.0)

        # Case 2: No btn_battle at all, ref_c == 0, only OCR on cards
        ctx2 = PerceptionContext(frame=None, detections=base_dets, all_ocr_text="简易武装箱 请选择1个 折叠小刀 光能电池 生命之花 幸运星")
        res2 = MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx2)
        self.assertGreaterEqual(float(res2), 0.95)

    def test_protagonist_select_tolerates_spurious_num_pop_with_protag_ocr(self):
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.scorer import MultiModalScorer

        dets = [
            {"class_name": "slot_shop", "box": [240, 220, 620, 740], "conf": 0.95, "similarity": 0.12},
            {"class_name": "slot_shop", "box": [1320, 220, 1700, 740], "conf": 0.94, "similarity": 0.76},
            {"class_name": "btn_refresh", "box": [280, 750, 480, 810], "conf": 0.88},
            {"class_name": "btn_refresh", "box": [1360, 750, 1560, 810], "conf": 0.87},
            {"class_name": "slot_front", "box": [800, 500, 900, 620], "conf": 0.97},
            {"class_name": "num_gold", "box": [1160, 840, 1400, 910], "conf": 0.96},
            {"class_name": "btn_battle", "box": [730, 840, 1140, 910], "conf": 0.95, "ocr": {"raw_text": "确认"}},
            {"class_name": "num_pop", "box": [380, 450, 490, 480], "conf": 0.65, "ocr": {"raw_text": "精英奖励"}},
        ]
        ctx_protag = PerceptionContext(frame=None, detections=dets, all_ocr_text="选择一个角色获得主角光环 返回备战界面 苦战寻宝 脆弱杀手 确认")
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, ctx_protag)), 0.98)

        # Without protagonist OCR keywords, num_pop still blocks PROTAGONIST_SELECT
        ctx_no_kw = PerceptionContext(frame=None, detections=dets, all_ocr_text="确认")
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, ctx_no_kw)), 0.0)

        # Dimmed/disabled confirm button before dragging a hero (btn_battle=0, btn_confirm=0) still scores PROTAGONIST_SELECT once full OCR confirms title
        dets_dimmed_confirm = [d for d in dets if d["class_name"] not in ("btn_battle", "btn_confirm")] + [
            {"class_name": "slot_front", "box": [905, 421, 1020, 537], "conf": 0.96},
        ]
        ctx_dimmed = PerceptionContext(frame=None, detections=dets_dimmed_confirm, all_ocr_text="选择一个角色获得主角光环 返回备战界面 终结火铳 苦战寻宝")
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, ctx_dimmed)), 0.98)

    def test_shop_decision_tolerates_dimmed_missed_refresh(self):
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.scorer import MultiModalScorer

        dets = [
            {"class_name": "slot_shop", "box": [300 + i * 250, 80, 530 + i * 250, 320], "conf": 0.98, "similarity": 0.99 if i in (1, 2, 3) else 0.0}
            for i in range(5)
        ] + [
            {"class_name": "slot_bench", "box": [220 + i * 100, 820, 310 + i * 100, 950], "conf": 0.99}
            for i in range(6)
        ] + [
            {"class_name": "btn_buy_exp", "box": [120, 820, 210, 950], "conf": 0.98},
            {"class_name": "num_gold", "box": [1550, 820, 1680, 950], "conf": 0.98},
            {"class_name": "btn_battle", "box": [1680, 620, 1900, 720], "conf": 0.96, "ocr": {"raw_text": "出战"}},
        ]
        ctx = PerceptionContext(frame=None, detections=dets, all_ocr_text="备战阶段 2-2 购买经验 出战")
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, ctx)), 0.90)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx)), 0.0)

    def test_env_select_with_enemy_affix_description_not_hijacked_by_special_multi_select(self):
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.scorer import MultiModalScorer

        base_cards = [
            {"class_name": "slot_shop", "box": [210, 220, 670, 860], "conf": 0.96, "ocr": {"raw_text": "敌后破坏 开局时，使一个已生成的敌人词缀失效。"}},
            {"class_name": "slot_shop", "box": [730, 220, 1190, 860], "conf": 0.96, "ocr": {"raw_text": "成功经验 在你升到8级后，进入接下来3个节点时，获得12经验。"}},
            {"class_name": "slot_shop", "box": [1250, 220, 1710, 860], "conf": 0.96, "ocr": {"raw_text": "劳务派遣合同 获得随机星徽，每次进入首领节点时，获得对应羁绊的随机角色。"}},
            {"class_name": "btn_battle", "box": [890, 950, 1270, 1020], "conf": 0.95, "ocr": {"raw_text": "十确认"}},
        ]
        # 1. With refresh button (exact 2026-12-06 11:13:59 screen)
        ctx_with_ref = PerceptionContext(
            frame=None,
            detections=base_cards + [{"class_name": "btn_refresh", "box": [640, 960, 710, 1010], "conf": 0.94}],
            all_ocr_text="十确认",
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.ENV_SELECT, ctx_with_ref)), 0.95)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx_with_ref)), 0.0)

        # 2. Without refresh button (0 refreshes left) still stays ENV_SELECT
        ctx_no_ref = PerceptionContext(frame=None, detections=base_cards, all_ocr_text="十确认")
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.ENV_SELECT, ctx_no_ref)), 0.95)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx_no_ref)), 0.0)

        # 3. Genuine affix-ban modal (选择禁用 / 苍龙灌世, no refresh button) still triggers SPECIAL_MULTI_SELECT
        ctx_real_ban = PerceptionContext(
            frame=None,
            detections=[
                {"class_name": "slot_shop", "box": [240, 240, 620, 720], "conf": 0.95, "ocr": {"raw_text": "侵蚀·随从强化"}},
                {"class_name": "slot_shop", "box": [760, 240, 1140, 720], "conf": 0.95, "ocr": {"raw_text": "区别对待"}},
                {"class_name": "btn_battle", "box": [880, 920, 1240, 990], "conf": 0.95, "ocr": {"raw_text": "选择禁用"}},
            ],
            all_ocr_text="苍龙灌世 冲洗掉一个敌人词缀 选择禁用",
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx_real_ban)), 0.98)

    def test_all_hacker_mod_equipment_restricted_to_silver_wolf(self):
        import json
        from core.decision.board_ledger import BoardLedger, FieldSlotState, ItemSlotState
        from core.decision.equipment_engine import EquipmentManager
        from core.decision.mechanics.equipment_catalog import get_equipment_role_constraints

        eq_items = json.loads((AUTOCHESS_ROOT / "data" / "equipment.json").read_text(encoding="utf-8"))
        hacker_items = [it["name"] for it in eq_items if it.get("category") in ("骇客改件", "改件")]
        self.assertGreaterEqual(len(hacker_items), 26)

        em = EquipmentManager()
        for name in hacker_items + ["bdfhq", "pjxp", "sjkby", "pmbd", "xkmj", "fsmj", "xhlskd", "hykd", "hyyxkd", "glyst"]:
            c = get_equipment_role_constraints(name)
            self.assertIsNotNone(c, f"Missing role constraint for hacker mod: {name}")
            self.assertTrue(em.can_equip_item_on_role(name, "银狼LV.999"), f"银狼LV.999 should be allowed: {name}")
            self.assertTrue(em.can_equip_item_on_role(name, "银狼"), f"银狼 should be allowed: {name}")
            self.assertFalse(em.can_equip_item_on_role(name, "那刻夏"), f"那刻夏 must be blocked: {name}")
            self.assertFalse(em.can_equip_item_on_role(name, "火花"), f"火花 must be blocked: {name}")

        # End-to-end plan_equipment_actions: 病毒防火墙 must NOT be equipped onto 那刻夏 when Silver Wolf is absent
        ledger_no_sw = BoardLedger()
        ledger_no_sw.field_slots = [FieldSlotState(slot_id=0, is_occupied=True, role_name="那刻夏", center=(500, 500))]
        ledger_no_sw.unassigned_items = [ItemSlotState(slot_id=0, item_name="病毒防火墙", center=(100, 300))]
        self.assertIsNone(em.plan_equipment_actions(ledger_no_sw))

        # When 银狼LV.999 is on board, 病毒防火墙 is equipped exclusively onto 银狼LV.999
        ledger_with_sw = BoardLedger()
        ledger_with_sw.field_slots = [
            FieldSlotState(slot_id=0, is_occupied=True, role_name="那刻夏", center=(500, 500)),
            FieldSlotState(slot_id=1, is_occupied=True, role_name="银狼LV.999", center=(700, 500)),
        ]
        ledger_with_sw.unassigned_items = [ItemSlotState(slot_id=0, item_name="病毒防火墙", center=(100, 300))]
        actions = em.plan_equipment_actions(ledger_with_sw)
        self.assertIsNotNone(actions)
        self.assertEqual(actions[0]["target_role"], "银狼LV.999")

    def test_tea_break_full_ocr_fallback_without_yolo_partner_or_buttons(self):
        from core.infra.action import ActionExecutor
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.nodes.tea_break_node import TeaBreakStateNode
        from core.state_machine.scorer import MultiModalScorer

        ocr_tokens = [
            {"text": "1-8", "box": [814, 80, 937, 126], "center": (875, 103)},
            {"text": "返回备战界面", "box": [1715, 87, 1868, 122], "center": (1791, 104)},
            {"text": "菇菇嘎嘎", "box": [904, 183, 1020, 221], "center": (962, 202)},
            {"text": "嘻嘻，我会满足你的愿望。", "box": [1296, 264, 1574, 294], "center": (1435, 279)},
            {"text": "准备合影，记录此刻", "box": [1146, 482, 1381, 523], "center": (1263, 502)},
            {"text": "记录场上与备战席角色，下一个奖励节点获得其", "box": [1149, 541, 1659, 572], "center": (1404, 556)},
            {"text": "临幕装备最多的同伴", "box": [1149, 650, 1378, 680], "center": (1263, 665)},
            {"text": "获得1个【那刻夏】。", "box": [1149, 722, 1372, 752], "center": (1260, 737)},
            {"text": "菇菇兔", "box": [290, 800, 380, 839], "center": (335, 819)},
            {"text": "返回", "box": [1147, 847, 1203, 875], "center": (1175, 861)},
        ]
        # Zero YOLO detections (only full-screen OCR tokens)
        ctx = PerceptionContext(
            frame=None, resolution=(1920, 1080), detections=[],
            ocr_tokens=ocr_tokens, all_ocr_text=" ".join(t["text"] for t in ocr_tokens),
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.TEA_BREAK, ctx)), 0.95)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, ctx)), 0.0)

        node = TeaBreakStateNode()
        res = node.step(ctx, ActionExecutor(dry_run=True))
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "tea_break_select_option")
        self.assertIn("准备合影", res.message)

    def test_hacker_mod_selection_modal_full_ocr_fallback_without_slot_shop(self):
        from core.infra.action import ActionExecutor
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode
        from core.state_machine.scorer import MultiModalScorer

        ocr_tokens = [
            {"text": "请选择1个骇客改件", "box": [780, 140, 1140, 185], "center": (960, 162)},
            {"text": "病毒防火墙", "box": [340, 460, 560, 505], "center": (450, 482)},
            {"text": "数据拷贝仪", "box": [850, 460, 1070, 505], "center": (960, 482)},
            {"text": "破解芯片", "box": [1360, 460, 1580, 505], "center": (1470, 482)},
            {"text": "确认选择", "box": [860, 920, 1060, 970], "center": (960, 945)},
        ]
        ctx = PerceptionContext(
            frame=None, resolution=(1920, 1080), detections=[],
            ocr_tokens=ocr_tokens, all_ocr_text=" ".join(t["text"] for t in ocr_tokens),
        )
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx)), 0.95)
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.ENV_SELECT, ctx)), 0.0)

        node = SpecialMultiSelectStateNode()
        res = node.step(ctx, ActionExecutor(dry_run=True))
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "special_equip_picked")

    def test_prep_screen_hud_ocr_tokens_never_hijacked_as_special_multi_select(self):
        from core.decision.equipment_engine import EquipmentManager
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.scorer import MultiModalScorer

        em = EquipmentManager()
        self.assertEqual(em.match_known_equipment("i0/3"), "")
        self.assertEqual(em.match_known_equipment("出战"), "")
        self.assertEqual(em.match_known_equipment("1-1"), "")
        self.assertTrue(bool(em.match_known_equipment("火力风暴潮")))
        self.assertTrue(bool(em.match_known_equipment("分身墨镜")))

        dets = (
            [{"class_name": "slot_front", "box": [600 + i * 90, 420, 680 + i * 90, 520]} for i in range(6)]
            + [{"class_name": "slot_bench", "box": [400 + i * 90, 860, 480 + i * 90, 960]} for i in range(9)]
            + [
                {"class_name": "btn_battle", "box": [1652, 745, 1920, 830], "ocr_text": "出战"},
                {"class_name": "btn_buy_exp", "box": [229, 857, 367, 1052]},
                {"class_name": "num_pop", "box": [835, 251, 1034, 334], "ocr_text": "i0/3"},
                {"class_name": "num_gold", "box": [1550, 860, 1700, 1020], "ocr_text": "3"},
            ]
        )
        ocr_tokens = [
            {"text": "1-1", "box": [450, 60, 520, 100], "center": (485, 80)},
            {"text": "i0/3", "box": [835, 251, 1034, 334], "center": (934, 292)},
            {"text": "出战", "box": [1652, 745, 1920, 830], "center": (1786, 787)},
            {"text": "购买经验", "box": [229, 857, 367, 920], "center": (298, 888)},
        ]
        ctx = PerceptionContext(
            frame=None, resolution=(1920, 1080), detections=dets,
            ocr_tokens=ocr_tokens, all_ocr_text="1-1 i0/3 3 80 出战",
        )
        self.assertEqual(float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx)), 0.0)
        self.assertGreaterEqual(float(MultiModalScorer.evaluate_state(StateID.COMBAT, ctx)), 0.95)

    def test_runner_unknown_full_ocr_enrichment_throttled_and_combat_safe(self):
        import numpy as np
        from core.state_machine.context import PerceptionContext
        from core.state_machine.runner import CurrencyWarGameRunner

        runner = CurrencyWarGameRunner.__new__(CurrencyWarGameRunner)
        runner._last_full_ocr_ts = 0.0
        runner._last_combat_activity_ts = 0.0
        runner._recognizer = None
        calls = {"n": 0}

        class _FakeOcr:
            def recognize_full_frame(self, frame, *, max_width=1280, use_cache=True):
                calls["n"] += 1
                return [{"text": "菇菇嘎嘎", "score": 0.99, "box": [900, 180, 1020, 220], "center": (960, 200)}]

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # 1. Blocked during auto_battle
        ctx_combat = PerceptionContext(frame=frame, detections=[{"class_name": "btn_auto_battle"}], extra_info={"ocr_engine": _FakeOcr()})
        self.assertFalse(runner._maybe_enrich_unknown_full_ocr(ctx_combat, frame))
        self.assertEqual(calls["n"], 0)

        # 2. Enriches non-combat UNKNOWN frame
        ctx_unk = PerceptionContext(frame=frame, detections=[], extra_info={"ocr_engine": _FakeOcr(), "_cached_all_texts": ""})
        self.assertTrue(runner._maybe_enrich_unknown_full_ocr(ctx_unk, frame, min_interval_s=1.5))
        self.assertEqual(calls["n"], 1)
        self.assertIn("菇菇嘎嘎", ctx_unk.all_ocr_text)
        self.assertNotIn("_cached_all_texts", ctx_unk.extra_info)

        # 3. Throttled on immediate next UNKNOWN frame
        ctx_unk2 = PerceptionContext(frame=frame, detections=[], extra_info={"ocr_engine": _FakeOcr()})
        self.assertFalse(runner._maybe_enrich_unknown_full_ocr(ctx_unk2, frame, min_interval_s=1.5))
        self.assertEqual(calls["n"], 1)

    def test_arbiter_blocks_pixel_motion_and_requires_two_frames_on_state_switch(self):
        import numpy as np
        from core.state_machine.arbiter import StarStateMachine
        from core.state_machine.base import BaseStateNode, StateID
        from core.state_machine.context import PerceptionContext

        class _StubNode(BaseStateNode):
            def __init__(self, sid, score_fn):
                super().__init__()
                self.state_id = sid
                self._score_fn = score_fn
            def evaluate_confidence(self, ctx):
                return self._score_fn(ctx), {}

        sm = StarStateMachine()
        mode = {"state": StateID.COMBAT}
        sm.register_node(_StubNode(StateID.COMBAT, lambda _c: 0.95 if mode["state"] == StateID.COMBAT else 0.0))
        sm.register_node(_StubNode(StateID.SETTLEMENT, lambda _c: 0.95 if mode["state"] == StateID.SETTLEMENT else 0.0))

        f_dark = np.zeros((320, 640, 3), dtype=np.uint8)
        f_mid = np.full((320, 640, 3), 90, dtype=np.uint8)
        f_bright = np.full((320, 640, 3), 180, dtype=np.uint8)
        dets = [{"class_name": "btn_battle"}]

        # Initial frame commits COMBAT
        sid, _, _, _ = sm.decide(PerceptionContext(frame=f_dark, detections=dets))
        self.assertEqual(sid, StateID.COMBAT)
        sm.current_state = StateID.COMBAT

        # Switch to SETTLEMENT while screen is still fading (dark -> mid, MAD=90): blocked by both state-switch gate and motion gate
        mode["state"] = StateID.SETTLEMENT
        sid1, _, _, _ = sm.decide(PerceptionContext(frame=f_mid, detections=dets))
        self.assertEqual(sid1, StateID.UNKNOWN)

        # Even on 2nd consecutive SETTLEMENT frame, large pixel motion (mid -> bright, MAD=90) must STILL block instant-modal bypass
        sid2, _, _, _ = sm.decide(PerceptionContext(frame=f_bright, detections=dets))
        self.assertEqual(sid2, StateID.UNKNOWN)

        # Once frame settles (bright -> bright, MAD=0) with streak >= 2, SETTLEMENT passes cleanly
        sid3, _, _, _ = sm.decide(PerceptionContext(frame=f_bright, detections=dets))
        self.assertEqual(sid3, StateID.SETTLEMENT)

    def test_wait_for_visual_transition_requires_quiet_settle_after_change(self):
        import threading
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import patch
        from core.state_machine._runner.guards import RunnerGuardMonitor

        f0 = np.zeros((320, 640, 3), dtype=np.uint8)
        f1 = np.full((320, 640, 3), 80, dtype=np.uint8)
        f2 = np.full((320, 640, 3), 160, dtype=np.uint8)
        frames = iter([f0, f1, f2, f2, f2, f2])
        grab_calls = {"n": 0}

        def _grab(**_k):
            grab_calls["n"] += 1
            return next(frames, f2), "mem", 0.0

        runner = SimpleNamespace(
            executor=SimpleNamespace(is_fused=False),
            _stop_event=threading.Event(),
            _paused=False,
            _grab_frame=_grab,
            recognizer=SimpleNamespace(count_detections=lambda _f: 3),
        )
        with patch("core.state_machine._runner.guards.ActionExecutor.check_kill_switch"):
            ok = RunnerGuardMonitor.wait_for_visual_transition(runner, prev_dets_count=2, timeout=0.9)
        self.assertTrue(ok)
        # Must wait through motion (f0->f1->f2) PLUS 2 consecutive quiet frames (>=5 grabs)
        self.assertGreaterEqual(grab_calls["n"], 5)


class TestAgentExperienceOptimizations(unittest.TestCase):
    def test_cli_lightweight_import_and_new_subcommand_flags(self):
        import base64
        import json
        import subprocess
        from core.agent_bridge.cli import _build_parser

        # 1. Pure HTTP CLI module must NOT eagerly load faiss/cv2/numpy/torch/onnxruntime
        probe = (
            "import sys; sys.path.insert(0, r'" + str(AUTOCHESS_ROOT) + "'); "
            "import core.agent_bridge.cli; "
            "heavy = [m for m in ('faiss','cv2','numpy','torch','onnxruntime') if m in sys.modules]; "
            "print(heavy)"
        )
        out = subprocess.check_output([sys.executable, "-c", probe], text=True, timeout=15).strip()
        self.assertEqual(out, "[]", f"CLI eagerly imported heavy modules: {out}")

        # 2. New CLI flags & subcommands parse cleanly
        parser = _build_parser()
        ns_exp = parser.parse_args(["act", "buy-exp", "--times", "5", "--delay", "0.1"])
        self.assertEqual(ns_exp.act_cmd, "buy-exp")
        self.assertEqual(ns_exp.times, 5)
        ns_min = parser.parse_args(["act", "pickup-all-minerals", "--rescan"])
        self.assertEqual(ns_min.act_cmd, "pickup-all-minerals")
        self.assertTrue(ns_min.rescan)
        ns_wu = parser.parse_args(["act", "wait-until", "--until", "modal", "--confirm-frames", "3"])
        self.assertEqual(ns_wu.confirm_frames, 3)
        b64_actions = base64.b64encode(json.dumps([{"action": "buy", "index": 0}]).encode("utf-8")).decode("ascii")
        ns_batch = parser.parse_args(["act", "batch", "--b64", b64_actions])
        self.assertEqual(ns_batch.actions_b64, b64_actions)
        ns_ov = parser.parse_args(["overlay", "say", "--stdin"])
        self.assertTrue(ns_ov.stdin)

        # 3. PowerShell wrapper exists and has zero hardcoded author paths
        ps1 = REPO_ROOT / "cli_plugin" / "cw.ps1"
        self.assertTrue(ps1.is_file(), "cli_plugin/cw.ps1 must exist")
        ps1_txt = ps1.read_text(encoding="utf-8")
        self.assertNotIn("A:\\StarRailAutoChess", ps1_txt)
        self.assertNotIn("33867.LING", ps1_txt)

    def test_ledger_sync_dedups_equipped_items_and_preserves_3star_crown(self):
        from core.decision.board_ledger import BoardLedger
        from core.decision.mechanics.ledger_sync import LedgerPerceptionSyncer
        from core.state_machine.context import PerceptionContext

        ledger = BoardLedger()
        syncer = LedgerPerceptionSyncer()
        # Frame 1: 3-star carry on front with 2 slot_item detections right beside it
        hero_det = {
            "class_name": "slot_front",
            "name": "那刻夏",
            "star": 3,
            "star_probs": {1: 0.02, 2: 0.03, 3: 0.93, 4: 0.02},
            "is_empty": False,
            "box": [600, 420, 720, 560],
            "center": (660, 490),
        }
        item_a = {
            "class_name": "slot_item",
            "name": "火力风暴潮",
            "is_empty": False,
            "box": [606, 550, 634, 578],
            "center": (620, 564),
        }
        item_b = {
            "class_name": "slot_item",
            "name": "高周波电锯",
            "is_empty": False,
            "box": [644, 550, 672, 578],
            "center": (658, 564),
        }
        ctx1 = PerceptionContext(frame=None, resolution=(1920, 1080), detections=[hero_det, item_a, item_b])
        syncer.sync_from_perception(ledger, ctx1)
        occ1 = [s for s in ledger.field_slots if s.is_occupied and s.role_name == "那刻夏"]
        self.assertEqual(len(occ1), 1)
        self.assertEqual(occ1[0].star, 3)
        # Must NEVER double-attach into ["火力风暴潮", "高周波电锯", "火力风暴潮"]
        self.assertEqual(occ1[0].equipped_items, ["火力风暴潮", "高周波电锯"])

        # Frame 2: crown/halo occludes bottom star ROI -> neutral uniform star_probs & raw star=1
        hero_occluded = dict(hero_det, star=1, star_probs={1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25})
        ctx2 = PerceptionContext(frame=None, resolution=(1920, 1080), detections=[hero_occluded, item_a, item_b])
        syncer.sync_from_perception(ledger, ctx2)
        occ2 = [s for s in ledger.field_slots if s.is_occupied and s.role_name == "那刻夏"]
        self.assertEqual(len(occ2), 1)
        self.assertEqual(occ2[0].star, 3, "3-star crowned carry must not flicker down to 1-star")
        self.assertEqual(occ2[0].equipped_items, ["火力风暴潮", "高周波电锯"])

    def test_wait_until_rejects_flash_frames_and_requires_confirm_frames(self):
        from unittest.mock import patch
        from core.agent_bridge.runtime import CurrencyWarsBridge

        bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
        bridge._lock = threading.RLock()
        bridge._executor = types.SimpleNamespace(is_fused=False)
        bridge._last_snapshot = {"state": {"id": "combat"}}
        bridge._last_diagnostics = {}
        bridge._last_ctx = None
        bridge._sleep_releasing_lock = lambda _s: None

        snaps = iter([
            # 1. Black flash during wave transition (brightness < 14) -> ignored
            {"ok": True, "state": {"id": "shop_decision"}, "hud": {"in_action": False, "is_modal": False},
             "diagnostics": {"brightness": 5.0}},
            # 2. Boss ult white overexposure flash (brightness > 235) -> ignored
            {"ok": True, "state": {"id": "settlement"}, "hud": {"in_action": False, "is_modal": True},
             "diagnostics": {"brightness": 248.0}},
            # 3. Single transient zero-OCR settlement frame -> streak=1 < 2 -> NOT returned
            {"ok": True, "state": {"id": "settlement"}, "hud": {"in_action": False, "is_modal": True},
             "ocr_summary": "", "modal": {}, "buttons": {}, "diagnostics": {"brightness": 115.0}},
            # 4. Still in combat -> streak resets to 0
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": True, "auto_combat": True, "is_modal": False},
             "diagnostics": {"brightness": 110.0}},
            # 5 & 6. Two consecutive genuine shop_decision frames -> confirmed!
            {"ok": True, "state": {"id": "shop_decision"}, "hud": {"in_action": False, "is_modal": False},
             "diagnostics": {"brightness": 120.0}},
            {"ok": True, "state": {"id": "shop_decision"}, "hud": {"in_action": False, "is_modal": False},
             "diagnostics": {"brightness": 121.0}},
        ])
        bridge.observe = lambda **_k: next(snaps)

        with patch("core.agent_bridge.runtime.time.sleep", return_value=None):
            res = bridge._act_wait_until({"until": "ready", "timeout_s": 30.0, "poll_interval_s": 0.1, "confirm_frames": 2}, False)
        self.assertTrue(res.ok)
        self.assertEqual(res.detail.get("polls"), 6)
        self.assertEqual(res.detail.get("confirmed_frames"), 2)
        self.assertEqual(res.detail.get("state_id"), "shop_decision")

    def test_compound_buy_exp_and_pickup_all_minerals_and_post_bag_refresh(self):
        from unittest.mock import patch
        from core.agent_bridge.runtime import CurrencyWarsBridge

        bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
        bridge._executor = types.SimpleNamespace(is_fused=False)
        bridge._last_ctx = None
        bridge._last_frame_dhash = "abc"
        bridge.ledger = types.SimpleNamespace(current_gold=10)
        bridge._handle_targets = {
            "btn:buy_exp": {"center": (300, 960), "box": [260, 930, 340, 990]},
            "mineral:0": {"center": (900, 500), "box": [880, 480, 920, 520]},
            "mineral:1": {"center": (500, 500), "box": [480, 480, 520, 520]},
            "mineral:2": {"center": (700, 500), "box": [680, 480, 720, 520]},
            "bag:0": {"handle": "bag:0", "name": "折叠小刀", "center": (1820, 300), "box": [1800, 280, 1840, 320]},
            "bag:1": {"handle": "bag:1", "name": "流星弓", "center": (1820, 360), "box": [1800, 340, 1840, 380]},
        }
        bridge._check_foreground_for_live_input = lambda _act, _d: None
        bridge._has_live_frame_source = lambda: False
        bridge._resolution = lambda: (1920, 1080)

        clicked_pts = []
        with patch("core.agent_bridge.runtime.click_target", side_effect=lambda _ex, t, ctx=None: (clicked_pts.append(t["center"]), True)[1]), \
             patch("core.agent_bridge.runtime.time.sleep", return_value=None):
            exp_res = bridge._act_buy_exp({"times": 4, "delay_s": 0.05}, False)
            self.assertTrue(exp_res.ok)
            self.assertEqual(exp_res.detail.get("clicks_done"), 2)
            self.assertEqual(exp_res.detail.get("ledger_gold"), 2)
            self.assertEqual(exp_res.detail.get("gold_note"), "stopped_early_insufficient_gold")

            clicked_pts.clear()
            min_res = bridge._act_pickup_all_minerals({"delay_s": 0.05}, False)
            self.assertTrue(min_res.ok)
            self.assertEqual(min_res.detail.get("picked"), 3)
            self.assertEqual(clicked_pts, [(500, 500), (700, 500), (900, 500)])

        # Post-drag bag refresh removes stale bag:1 and re-indexes remaining item to bag:0
        post_bag = bridge._extract_post_bag_from_dets([
            {"class_name": "slot_item", "name": "流星弓", "is_empty": False, "box": [1800, 280, 1840, 320], "center": (1820, 300)},
        ], refresh_handles=True)
        self.assertEqual(len(post_bag), 1)
        self.assertEqual(post_bag[0]["handle"], "bag:0")
        self.assertEqual(post_bag[0]["name"], "流星弓")
        self.assertIn("bag:0", bridge._handle_targets)
        self.assertNotIn("bag:1", bridge._handle_targets)

    def test_confirm_dialog_text_and_danger_warning(self):
        from core.agent_bridge.runtime import CurrencyWarsBridge
        from core.state_machine.context import PerceptionContext

        bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
        bridge._recognizer = None
        ctx = PerceptionContext(
            frame=None,
            resolution=(1920, 1080),
            detections=[{"class_name": "btn_confirm", "box": [1020, 680, 1180, 730], "center": (1100, 705)}],
            ocr_tokens=[
                {"text": "提示", "box": [920, 340, 1000, 380], "center": (960, 360)},
                {"text": "该角色已拥有主角光环，是否替换原有光环？", "box": [660, 460, 1260, 510], "center": (960, 485)},
                {"text": "毒药专家", "box": [880, 520, 1040, 560], "center": (960, 540)},
            ],
        )
        info = bridge._extract_confirm_dialog_info(
            ctx, sw=1920, sh=1080, confirm_det=ctx.detections[0], modal_cards=[], run_ocr=True,
        )
        self.assertTrue(info.get("is_confirm_dialog"))
        self.assertIn("是否替换原有光环", info.get("text", ""))
        self.assertIn("high_risk_confirm_dialog", info.get("danger_warning", ""))

    def test_unknown_stable_fallback_emits_image_and_ocr_but_combat_suppresses(self):
        import tempfile
        import numpy as np
        from unittest.mock import patch
        from core.agent_bridge.runtime import CurrencyWarsBridge, _apply_observe_projection
        from core.decision.board_ledger import BoardLedger
        from core.state_machine.context import PerceptionContext

        with tempfile.TemporaryDirectory() as tmp:
            bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
            bridge._capture_dir = Path(tmp)
            bridge.ledger = BoardLedger()
            bridge._syncer = types.SimpleNamespace(sync_from_perception=lambda *_a, **_k: None)
            bridge._handle_targets = {}
            bridge._last_frame_dhash = ""
            bridge._last_diagnostics = {"brightness": 120.0, "diff_mean": 0.2, "frame_changed": False, "dhash": "abc"}
            bridge._last_combat_ts = 0.0
            bridge.match_quota = types.SimpleNamespace(observe=lambda _c, state_id="": {"enabled": False, "quota_reached": False})
            bridge._recognizer = types.SimpleNamespace(
                ocr_engine=types.SimpleNamespace(
                    recognize_full_frame=lambda _f, max_width=1280, use_cache=True: [
                        {"text": "神秘按钮", "score": 0.96, "box": [880, 510, 1040, 570], "center": (960, 540)},
                    ]
                )
            )
            frame = np.full((360, 640, 3), 120, dtype=np.uint8)
            ctx_unk = PerceptionContext(frame=frame, resolution=(1920, 1080), detections=[], ocr_tokens=[], all_ocr_text="")
            snap_unk = bridge._build_snapshot(
                ctx=ctx_unk, report={"all_slots": []}, source="test", latency_ms={"total": 10.0},
                annotated_image=None, with_hints=False, run_ocr=True,
            )
            self.assertEqual(snap_unk.state["id"], "unknown")
            self.assertIsNotNone(snap_unk.unknown_fallback)
            fb = snap_unk.unknown_fallback
            self.assertTrue(Path(fb["image_path"]).is_file(), "unknown_fallback.image_path must be written to disk")
            self.assertEqual(len(fb["ocr_elements"]), 1)
            self.assertEqual(fb["ocr_elements"][0]["text"], "神秘按钮")
            self.assertEqual(fb["ocr_elements"][0]["center"], [960, 540])
            compact_d = _apply_observe_projection(
                snap_unk.to_dict(), compact=True, diagnostics_info=bridge._last_diagnostics,
            )
            self.assertIn("unknown_fallback", compact_d)
            self.assertFalse(bool((compact_d.get("diagnostics") or {}).get("do_not_read_image", True)))

            # Auto-combat frame MUST suppress unknown_fallback and enforce do_not_read_image=True
            ctx_combat = PerceptionContext(
                frame=frame, resolution=(1920, 1080),
                detections=[{"class_name": "btn_auto_battle", "box": [1720, 40, 1800, 90], "center": (1760, 65)}],
                ocr_tokens=[], all_ocr_text="",
            )
            snap_combat = bridge._build_snapshot(
                ctx=ctx_combat, report={"all_slots": []}, source="test", latency_ms={"total": 10.0},
                annotated_image=None, with_hints=False, run_ocr=True,
            )
            self.assertIsNone(snap_combat.unknown_fallback)
            self.assertTrue(bool(snap_combat.hud.get("do_not_read_image")))

    def test_prep_combat_state_not_auto_combat_and_combat_end_ignores_unknown_glitches(self):
        from unittest.mock import patch
        from core.agent_bridge.runtime import CurrencyWarsBridge
        from core.decision.board_ledger import BoardLedger
        from core.state_machine.context import PerceptionContext
        from core.state_machine.match_quota import MatchQuotaTracker

        bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
        bridge._executor = types.SimpleNamespace(is_fused=False)
        bridge._last_ctx = None
        bridge._last_snapshot = None
        bridge._last_diagnostics = {"brightness": 120.0, "dhash": "1111"}
        bridge._last_combat_ts = 0.0
        bridge._last_combat_dhash = ""
        bridge._recognizer = None
        bridge._handle_targets = {}
        bridge.ledger = BoardLedger()
        bridge.match_quota = MatchQuotaTracker(target_matches=0)
        bridge._sleep_releasing_lock = lambda _s: None

        # 1. Closed-shop prep board (state.id == "combat", btn_battle ready, not in_action) -> auto_combat MUST be False
        dets = [
            {"class_name": "slot_front", "conf": 0.9, "box": [400 + i * 100, 420, 480 + i * 100, 520], "center": (440 + i * 100, 470)}
            for i in range(6)
        ] + [
            {"class_name": "slot_bench", "conf": 0.9, "box": [320 + i * 100, 740, 400 + i * 100, 840], "center": (360 + i * 100, 790)}
            for i in range(6)
        ] + [
            {"class_name": "btn_battle", "conf": 0.92, "box": [1620, 830, 1840, 920], "center": (1730, 875), "ocr_text": "出战"},
            {"class_name": "num_gold", "conf": 0.9, "box": [1260, 950, 1340, 995], "center": (1300, 972)},
        ]
        ctx_prep = PerceptionContext(resolution=(1920, 1080), detections=dets, ocr_tokens=[{"text": "出战", "box": [1620, 830, 1840, 920], "center": (1730, 875)}], all_ocr_text="出战")
        snap_prep = bridge._build_snapshot(
            ctx=ctx_prep, report={"all_slots": []}, source="test", latency_ms={"total": 5.0},
            annotated_image=None, with_hints=False, run_ocr=True,
        )
        self.assertEqual(snap_prep.state["id"], "combat")
        self.assertFalse(bool(snap_prep.hud.get("auto_combat")))
        self.assertFalse(bool(snap_prep.hud.get("do_not_read_image")))

        # 2. wait_until(combat_end) ignores mid-battle unknown frames & exits on closed-shop prep board
        snaps = iter([
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": True, "auto_combat": True, "is_modal": False}, "buttons": {}, "diagnostics": {"brightness": 115.0}},
            # Transient mid-battle unknown frame (no modal, no battle button) -> MUST NOT match
            {"ok": True, "state": {"id": "unknown"}, "hud": {"in_action": False, "auto_combat": False, "is_modal": False}, "buttons": {}, "diagnostics": {"brightness": 110.0}},
            {"ok": True, "state": {"id": "unknown"}, "hud": {"in_action": False, "auto_combat": False, "is_modal": False}, "buttons": {}, "diagnostics": {"brightness": 112.0}},
            # Combat finished -> closed-shop prep board (state=combat, auto_combat=False, battle button ready) x2 -> match!
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": False, "auto_combat": False, "is_modal": False}, "buttons": {"battle": {"handle": "btn:battle"}}, "diagnostics": {"brightness": 120.0}},
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": False, "auto_combat": False, "is_modal": False}, "buttons": {"battle": {"handle": "btn:battle"}}, "diagnostics": {"brightness": 121.0}},
        ])
        bridge.observe = lambda **_k: next(snaps)
        with patch("core.agent_bridge.runtime.time.sleep", return_value=None):
            res = bridge._act_wait_until({"until": "combat_end", "poll_interval_s": 0.1, "confirm_frames": 2}, False)
        self.assertTrue(res.ok)
        self.assertEqual(res.detail.get("polls"), 5)
        self.assertEqual(res.detail.get("state_id"), "combat")

    def test_protagonist_slot_prefers_centered_halo_over_upper_board_front(self):
        from unittest.mock import patch
        from core.agent_bridge.runtime import CurrencyWarsBridge
        from core.decision.board_ledger import BoardLedger
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.match_quota import MatchQuotaTracker

        bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
        bridge._last_diagnostics = {"brightness": 120.0, "dhash": "2222"}
        bridge._last_combat_ts = 0.0
        bridge._last_combat_dhash = ""
        bridge._recognizer = None
        bridge._handle_targets = {}
        bridge.ledger = BoardLedger()
        bridge.match_quota = MatchQuotaTracker(target_matches=0)

        # Off-center front:2 at (1032, 440) has smaller y than real centered halo slot at (962, 478)
        dets = [
            {"class_name": "slot_front", "conf": 0.9, "box": [992, 400, 1072, 480], "center": (1032, 440), "name": "藿藿"},
            {"class_name": "slot_front", "conf": 0.9, "box": [922, 438, 1002, 518], "center": (962, 478), "name": ""},
            {"class_name": "slot_shop", "conf": 0.9, "box": [500, 220, 740, 560], "center": (620, 390)},
            {"class_name": "slot_shop", "conf": 0.9, "box": [1180, 220, 1420, 560], "center": (1300, 390)},
        ]
        ctx = PerceptionContext(resolution=(1920, 1080), detections=dets)
        with patch("core.agent_bridge.runtime.MultiModalScorer.evaluate_state", side_effect=lambda sid, _c: 0.98 if sid == StateID.PROTAGONIST_SELECT else 0.0):
            snap = bridge._build_snapshot(
                ctx=ctx, report={"all_slots": []}, source="test", latency_ms={"total": 5.0},
                annotated_image=None, with_hints=False, run_ocr=False,
            )
        self.assertEqual(snap.state["id"], "protagonist_select")
        pslot = snap.modal.get("protagonist_slot") or {}
        self.assertEqual(pslot.get("center"), [962, 478])

    def test_click_item_verifies_box_open_and_deploy_auto_closes_shop(self):
        from unittest.mock import patch
        import numpy as np
        from core.agent_bridge.runtime import CurrencyWarsBridge

        bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
        bridge._executor = types.SimpleNamespace(is_fused=False)
        static_frame = np.full((1080, 1920, 3), 100, dtype=np.uint8)
        bridge._last_ctx = types.SimpleNamespace(frame=static_frame, resolution=(1920, 1080))
        bridge._last_frame_dhash = "xyz"
        bridge._last_snapshot = {"hud": {"shop_open": True}}
        bridge.ledger = types.SimpleNamespace(record_deploy=lambda *a, **k: None)
        bridge._handle_targets = {
            "bench:0": {"handle": "bench:0", "name": "简易武装箱", "clickable_box": True, "center": [500, 790], "box": [460, 750, 540, 830]},
            "back:0": {"handle": "back:0", "name": "", "occupied": False, "center": [600, 720], "box": [560, 680, 640, 760]},
            "btn:gold": {"handle": "btn:gold", "center": [1300, 972], "box": [1260, 950, 1340, 995]},
        }
        bridge._check_foreground_for_live_input = lambda _a, _d: None
        bridge._has_live_frame_source = lambda: True
        bridge._grab_post_drag_frame = lambda: static_frame.copy()
        bridge._resolution = lambda: (1920, 1080)
        bridge._geom = lambda: (1920, 1080, bridge._last_ctx)

        # 1. click_item on unchanged frame -> retries then fails with box_not_opened
        with patch("core.agent_bridge.runtime.click_target", return_value=True), \
             patch("core.agent_bridge.runtime.time.sleep", return_value=None):
            res_box = bridge._act_click_item({"target": "bench:0"}, False)
        self.assertFalse(res_box.ok)
        self.assertEqual(res_box.reason, "box_not_opened")
        self.assertEqual(res_box.detail.get("attempts"), 2)

        # 2. deploy to back:0 while shop_open=True -> auto-closes shop before drag
        clicks = []
        with patch("core.agent_bridge.runtime.click_target", side_effect=lambda _ex, t, ctx=None: (clicks.append(t.get("handle")), True)[1]), \
             patch("core.agent_bridge.runtime.time.sleep", return_value=None):
            bridge._drag_between = lambda *a, **k: (True, "", {})
            res_dep = bridge._act_deploy({"from": "bench:0", "to": "back:0"}, False)
        self.assertTrue(res_dep.ok)
        self.assertTrue(res_dep.detail.get("auto_closed_shop"))
        self.assertEqual(clicks, ["btn:gold"])

    def test_match_quota_persists_across_reconnect(self):
        import tempfile
        from core.state_machine.match_quota import MatchQuotaTracker

        with tempfile.TemporaryDirectory() as tmpdir:
            qpath = Path(tmpdir) / "quota.json"
            q1 = MatchQuotaTracker(target_matches=0, persist_path=qpath)
            q1.set_target(3, reset_counters=True)
            q1.observe(None, state_id="combat", lobby_btn_override=False)
            q1.observe(None, state_id="lobby", lobby_btn_override=True)
            self.assertEqual(q1.target_matches, 3)
            self.assertEqual(q1.matches_started, 2)

            # Simulate backend reconnect / fresh process
            q2 = MatchQuotaTracker(target_matches=0, persist_path=qpath)
            self.assertEqual(q2.target_matches, 3)
            self.assertEqual(q2.matches_started, 2)
            self.assertFalse(q2.quota_reached)

    def test_dwm_extended_frame_bounds_zero_offset_wgc_mapping(self):
        from core.infra.geometry import CoordinateTransformer, WindowGeometry

        # Exact live Star Rail windowed geometry on 125% DPI monitor
        geom = WindowGeometry(
            hwnd=1,
            win_rect=(791, 137, 2729, 1264),
            cli_rect=(0, 0, 1920, 1080),
            client_origin=(800, 175),
            desktop_size=(2560, 1600),
            dwm_rect=(799, 137, 2721, 1256),
        )
        # WGC 1922x1119 maps 1:1 onto dwm_rect with zero shadow stretch
        self.assertEqual(CoordinateTransformer._to_screen(geom, 960, 930, cap_w=1922, cap_h=1119), (1759, 1067))
        # BitBlt 1920x1080 maps 1:1 onto client_origin
        self.assertEqual(CoordinateTransformer._to_screen(geom, 960, 892, cap_w=1920, cap_h=1080), (1760, 1067))

    def test_observe_dropout_rescan_refresh_dedup_gold_conflict_and_phase(self):
        from unittest.mock import patch
        from core.agent_bridge.protocol import ObservationSnapshot
        from core.agent_bridge.runtime import CurrencyWarsBridge
        from core.decision.board_ledger import BoardLedger
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.match_quota import MatchQuotaTracker

        # 1. Dropout rescan triggers for shop_open + empty shop[] and prep + empty front[]
        s_bad_shop = ObservationSnapshot(state={"id": "shop_decision"}, hud={"shop_open": True, "is_modal": False, "auto_combat": False}, shop=[])
        s_ok_shop = ObservationSnapshot(state={"id": "shop_decision"}, hud={"shop_open": True, "is_modal": False, "auto_combat": False}, shop=[{"handle": "shop:0"}])
        self.assertTrue(CurrencyWarsBridge._needs_dropout_rescan(s_bad_shop))
        self.assertFalse(CurrencyWarsBridge._needs_dropout_rescan(s_ok_shop))
        self.assertTrue(CurrencyWarsBridge._rescan_improved(s_bad_shop, s_ok_shop))

        s_bad_front = ObservationSnapshot(state={"id": "combat"}, hud={"shop_open": False, "is_modal": False, "auto_combat": False}, board={"front": [], "back": []}, bench=[{"handle": "bench:0"}])
        self.assertTrue(CurrencyWarsBridge._needs_dropout_rescan(s_bad_front))

        # 2. Overlapping btn_refresh dedup + 1-to-1 card refresh_handle pairing + gold_conflict + hud.phase
        bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
        bridge._last_diagnostics = {"brightness": 120.0, "dhash": "3333"}
        bridge._last_combat_ts = 0.0
        bridge._last_combat_dhash = ""
        bridge._recognizer = None
        bridge._handle_targets = {}
        bridge.ledger = BoardLedger()
        bridge.ledger.current_gold = 23
        bridge.match_quota = MatchQuotaTracker(target_matches=0)

        dets = [
            # 3 overlapping duplicate detections of the same left refresh button -> must dedup to 1 refresh:0
            {"class_name": "btn_refresh", "conf": 0.92, "box": [440, 760, 520, 810], "center": (480, 785)},
            {"class_name": "btn_refresh", "conf": 0.85, "box": [445, 762, 525, 812], "center": (485, 787)},
            {"class_name": "btn_refresh", "conf": 0.78, "box": [442, 758, 522, 808], "center": (482, 783)},
            # 3 modal cards spread across x=480, 960, 1440 -> ONLY card:0 should get refresh:0
            {"class_name": "slot_shop", "conf": 0.9, "box": [360, 300, 600, 700], "center": (480, 500), "ocr_text": "卡A"},
            {"class_name": "slot_shop", "conf": 0.9, "box": [840, 300, 1080, 700], "center": (960, 500), "ocr_text": "卡B"},
            {"class_name": "slot_shop", "conf": 0.9, "box": [1320, 300, 1560, 700], "center": (1440, 500), "ocr_text": "卡C"},
            # Conflicting gold OCR (239) vs ctx.gold (23)
            {"class_name": "num_gold", "conf": 0.9, "box": [1260, 950, 1340, 995], "center": (1300, 972), "extracted_value": 23, "ocr_text": "239"},
        ]
        ctx = PerceptionContext(resolution=(1920, 1080), detections=dets)
        with patch("core.agent_bridge.runtime.MultiModalScorer.evaluate_state", side_effect=lambda sid, _c: 0.95 if sid == StateID.STRATEGY_SELECT else 0.0):
            snap = bridge._build_snapshot(
                ctx=ctx, report={"all_slots": []}, source="test", latency_ms={"total": 5.0},
                annotated_image=None, with_hints=False, run_ocr=True,
            )
        self.assertEqual(len(snap.buttons.get("refresh_all") or []), 1)
        cards = snap.modal.get("cards") or []
        self.assertEqual(cards[0].get("refresh_handle"), "refresh:0")
        self.assertNotIn("refresh_handle", cards[1])
        self.assertNotIn("refresh_handle", cards[2])
        self.assertTrue(bool(snap.hud.get("gold_conflict")))
        self.assertEqual((snap.hud.get("gold_candidates") or {}).get("btn_ocr"), 239)
        self.assertEqual(snap.hud.get("phase"), "modal")

    def test_wait_until_combat_end_post_battle_grace_and_auto_focus(self):
        import time as _t
        from unittest.mock import patch
        from core.agent_bridge.runtime import CurrencyWarsBridge

        bridge = CurrencyWarsBridge.__new__(CurrencyWarsBridge)
        bridge.require_foreground = True
        bridge._auto_focus_on_input = True
        bridge._last_snapshot = None
        bridge._last_diagnostics = {"brightness": 120.0}
        bridge._last_battle_click_ts = _t.monotonic()
        bridge._sleep_releasing_lock = lambda _s: None

        # 1. Auto-focus recovers foreground before rejecting
        fg_state = {"fg": False, "calls": 0}
        def _is_fg(hwnd=None):
            return fg_state["fg"]
        def _ensure_fg(hwnd=None, auto_focus=False):
            fg_state["calls"] += 1
            if auto_focus:
                fg_state["fg"] = True
                return True
            return False
        bridge._executor = types.SimpleNamespace(
            is_fused=False,
            get_game_hwnd=lambda: 12345,
            is_game_foreground=_is_fg,
            ensure_foreground_focus=_ensure_fg,
        )
        with patch("core.agent_bridge.runtime.time.sleep", return_value=None):
            self.assertIsNone(bridge._check_foreground_for_live_input("buy", False))
        self.assertEqual(fg_state["calls"], 1)

        # 2. Post-battle grace window prevents instant exit on pre-battle combat/prep frames before battle starts
        snaps = iter([
            # Pre-battle frames right after clicking battle (<4.5s, saw_combat=False) -> MUST NOT match
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": False, "auto_combat": False, "is_modal": False}, "buttons": {"battle": {"handle": "btn:battle"}}, "diagnostics": {"brightness": 120.0}},
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": False, "auto_combat": False, "is_modal": False}, "buttons": {"battle": {"handle": "btn:battle"}}, "diagnostics": {"brightness": 120.0}},
            # Battle actually begins -> sets saw_combat=True
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": True, "auto_combat": True, "is_modal": False}, "buttons": {}, "diagnostics": {"brightness": 115.0}},
            # Battle ends -> returns to prep board x2 -> NOW matches!
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": False, "auto_combat": False, "is_modal": False}, "buttons": {"battle": {"handle": "btn:battle"}}, "diagnostics": {"brightness": 120.0}},
            {"ok": True, "state": {"id": "combat"}, "hud": {"in_action": False, "auto_combat": False, "is_modal": False}, "buttons": {"battle": {"handle": "btn:battle"}}, "diagnostics": {"brightness": 120.0}},
        ])
        bridge.observe = lambda **_k: next(snaps)
        with patch("core.agent_bridge.runtime.time.sleep", return_value=None):
            res = bridge._act_wait_until({"until": "combat_end", "poll_interval_s": 0.1, "confirm_frames": 2}, False)
        self.assertTrue(res.ok)
        self.assertEqual(res.detail.get("polls"), 5)

    def test_playbook_query_next_queries_affix_risk_blackbox_conf_and_extra_btn_coords(self):
        from core.agent_bridge.coach_monitor import compute_blackbox_empirical_stats
        from core.agent_bridge.runtime import CurrencyWarsBridge, _strip_snapshot_coords

        bridge = CurrencyWarsBridge(lazy_vision=True, dry_run=True)
        # 1. Playbook index & specific carry one-call compendium
        pb_idx = bridge.query("playbook")
        self.assertTrue(pb_idx.get("ok"))
        self.assertEqual(pb_idx.get("mode"), "index")
        self.assertGreater(pb_idx.get("count", 0), 5)

        pb = bridge.query("playbook", name="阿格莱雅")
        self.assertTrue(pb.get("ok"))
        self.assertEqual((pb.get("carry") or {}).get("name"), "阿格莱雅")
        self.assertIsInstance(pb.get("support_positions"), dict)
        self.assertGreater(len(pb.get("bis_recipes") or []), 0)
        self.assertIsInstance(pb.get("redlines"), list)
        self.assertIn("next_queries", pb)

        # 2. Affix includes risk_level & next_queries
        af = bridge.query("affix", limit=5)
        self.assertTrue(af.get("ok"))
        self.assertIn("next_queries", af)
        if af.get("affixes"):
            self.assertIn(af["affixes"][0].get("risk_level"), ("high", "medium", "low"))

        # 3. blackbox_stats tags low_sample confidence
        bb = compute_blackbox_empirical_stats([
            {"primary_carry": "阿格莱雅", "main_bond": "连击", "cleared": True, "rank_grade": "SSS", "final_hp": 80, "bosses": ["可可利亚"], "affixes": ["首领强化"]},
        ])
        self.assertEqual(bb["by_carry"]["阿格莱雅"]["confidence"], "low_sample")

        # 4. Compact mode preserves buttons.extra[].center while stripping regular buttons
        stripped = _strip_snapshot_coords({
            "buttons": {
                "battle": {"handle": "btn:battle", "box": [1, 2, 3, 4], "center": [2, 3]},
                "extra": [{"handle": "btn:extra:0", "ocr": "关闭", "box": [1800, 50, 1880, 100], "center": [1840, 75]}],
            }
        })
        self.assertNotIn("center", stripped["buttons"]["battle"])
        self.assertEqual(stripped["buttons"]["extra"][0]["center"], [1840, 75])
        self.assertNotIn("box", stripped["buttons"]["extra"][0])

    def test_record_match_lesson_protection_and_ssot_query_polish(self):
        import tempfile
        from core.agent_bridge.coach_monitor import (
            compute_blackbox_empirical_stats,
            read_agent_lessons,
            record_agent_lesson,
            record_coach_match,
        )
        from core.agent_bridge.runtime import CurrencyWarsBridge

        # 1. record_coach_match formats list key_lessons cleanly & never overwrites curated record_agent_lesson
        with tempfile.TemporaryDirectory() as tmpdir:
            mpath = Path(tmpdir) / "matches.jsonl"
            spath = Path(tmpdir) / "stats.json"
            lpath = Path(tmpdir) / "lessons.md"

            # First: curated lesson for match_curated
            cur = record_agent_lesson(
                "精修教训：绯英锁主C不贪多余副C",
                match_id="match_curated",
                primary_carry="绯英",
                main_bond="欢愉",
                outcome="cleared",
                rank_grade="SSS",
                lessons_path=lpath,
            )
            self.assertTrue(cur.get("ok"))

            # Subsequent record_coach_match for same match_id with list key_lessons MUST NOT clobber curated entry
            r1 = record_coach_match(
                {
                    "match_id": "match_curated",
                    "primary_carry": "绯英",
                    "main_bond": "欢愉",
                    "cleared": True,
                    "rank_grade": "SSS",
                    "final_hp": 72,
                    "key_lessons": ["粗糙条目A", "粗糙条目B"],
                },
                memory_path=mpath,
                stats_path=spath,
                lessons_path=lpath,
            )
            self.assertTrue(r1.get("ok"))
            self.assertTrue((r1.get("public_lesson") or {}).get("skipped"))
            self.assertEqual((r1.get("public_lesson") or {}).get("reason"), "existing_match_lesson")

            # New match_id with list key_lessons -> joins cleanly with '；', never Python list repr
            r2 = record_coach_match(
                {
                    "match_id": "match_new",
                    "primary_carry": "阿格莱雅",
                    "main_bond": "连击",
                    "cleared": True,
                    "rank_grade": "SS",
                    "final_hp": 64,
                    "key_lessons": ["开局锁连击阿格莱雅", "光环优先选攻速"],
                },
                memory_path=mpath,
                stats_path=spath,
                lessons_path=lpath,
            )
            self.assertTrue(r2.get("ok"))
            self.assertFalse(bool((r2.get("public_lesson") or {}).get("skipped")))

            les = read_agent_lessons(lessons_path=lpath)
            by_mid = {e["match_id"]: e["lesson"] for e in les.get("entries") or []}
            self.assertEqual(by_mid.get("match_curated"), "精修教训：绯英锁主C不贪多余副C")
            self.assertEqual(by_mid.get("match_new"), "开局锁连击阿格莱雅；光环优先选攻速")
            self.assertNotIn("['", by_mid.get("match_new", ""))

            # compute_blackbox_empirical_stats also formats list key_lessons cleanly
            bb = compute_blackbox_empirical_stats([
                {"match_id": "m1", "primary_carry": "阿格莱雅", "cleared": True, "key_lessons": ["要点1", "要点2"]},
            ])
            self.assertEqual(bb["recent_lessons"][0]["lesson"], "要点1；要点2")

        # 2. SSOT query polish: prior_bias inline, boss critical-first, item equipment-first
        bridge = CurrencyWarsBridge(lazy_vision=True, dry_run=True)
        try:
            st = bridge.query("strategy", name="专家招募", limit=5)
            self.assertTrue(st.get("ok"))
            st_rows = st.get("strategies") or []
            self.assertGreater(len(st_rows), 0)
            self.assertIn("prior_bias", st_rows[0])
            self.assertTrue(any(isinstance(r.get("prior_bias"), float) for r in st_rows))

            ev = bridge.query("environment", name="群攻概念股", limit=5)
            self.assertTrue(ev.get("ok"))
            ev_rows = ev.get("environments") or []
            self.assertGreater(len(ev_rows), 0)
            self.assertIsInstance(ev_rows[0].get("prior_bias"), float)

            hl = bridge.query("halo", name="五冕之王", limit=5)
            self.assertTrue(hl.get("ok"))
            hl_rows = hl.get("halos") or []
            self.assertGreater(len(hl_rows), 0)
            self.assertIsInstance(hl_rows[0].get("prior_bias"), float)

            # Bosses without active match surface critical bosses first on page 1
            bs = bridge.query("boss", name="all", limit=5)
            self.assertTrue(bs.get("ok"))
            bs_rows = bs.get("bosses") or []
            self.assertGreaterEqual(len(bs_rows), 3)
            self.assertEqual((bs_rows[0].get("counter") or {}).get("severity"), "critical")
            self.assertEqual((bs_rows[1].get("counter") or {}).get("severity"), "critical")
            self.assertEqual((bs_rows[2].get("counter") or {}).get("severity"), "critical")

            # Item full catalog leads with craftable equipment rather than clickable contracts
            its = bridge.query("item", name="", limit=10)
            self.assertTrue(its.get("ok"))
            first_items = its.get("items") or []
            self.assertEqual(len(first_items), 10)
            self.assertTrue(all(x.get("kind") == "equipment" for x in first_items))
            self.assertFalse(any("聘用书" in str(x.get("name") or "") for x in first_items))
        finally:
            bridge.close()

    def test_catgirl_round2_cli_aliases_modal_ocr_shop_open_gold_debounce_star_and_roll_and_buy(self):
        import numpy as np
        from unittest.mock import patch
        from core.agent_bridge.cli import _act_params, _build_parser
        from core.agent_bridge.runtime import CurrencyWarsBridge
        from core.decision.board_ledger import BoardLedger
        from core.decision.mechanics.ledger_sync import LedgerPerceptionSyncer
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.match_quota import MatchQuotaTracker

        # 1. CLI alias parity: equipment + --name, sell --unit, equip --item, advance, overlay say positional, roll-and-buy
        parser = _build_parser()
        ns_q1 = parser.parse_args(["query", "equipment", "--name", "追逐星辰"])
        self.assertEqual(ns_q1.query_cmd, "equipment")
        self.assertEqual(ns_q1.name_opt, "追逐星辰")
        ns_q2 = parser.parse_args(["query", "item", "追逐星辰"])
        self.assertEqual(ns_q2.name, "追逐星辰")

        cmd_sell, p_sell = _act_params(parser.parse_args(["act", "sell", "--unit", "bench:2"]))
        self.assertEqual(cmd_sell, "sell")
        self.assertEqual(p_sell.get("target"), "bench:2")
        cmd_eq, p_eq = _act_params(parser.parse_args(["act", "equip", "--item", "bag:1", "--to", "front:0"]))
        self.assertEqual(cmd_eq, "equip")
        self.assertEqual(p_eq.get("from"), "bag:1")
        cmd_adv, _ = _act_params(parser.parse_args(["act", "advance"]))
        self.assertEqual(cmd_adv, "advance")
        cmd_rb, p_rb = _act_params(parser.parse_args(["act", "roll-until", "--targets", "阿格莱雅,瓦尔特", "--max-rolls", "8", "--min-gold", "30"]))
        self.assertEqual(cmd_rb, "roll_until")
        self.assertEqual(p_rb.get("max_rolls"), 8)
        self.assertEqual(p_rb.get("min_gold"), 30)
        ns_say = parser.parse_args(["overlay", "say", "本回合稳血连胜"])
        self.assertEqual(ns_say.text_pos, "本回合稳血连胜")

        # 2. Halo-badge 2->3 star spike guard (single noisy frame cannot lock 2-star into 3-star)
        ledger = BoardLedger()
        syncer = LedgerPerceptionSyncer()
        welt_2 = {"class_name": "slot_front", "name": "瓦尔特", "star": 2, "star_probs": {1: 0.05, 2: 0.90, 3: 0.05}, "is_empty": False, "box": [600, 420, 720, 560], "center": (660, 490)}
        syncer.sync_from_perception(ledger, PerceptionContext(frame=None, resolution=(1920, 1080), detections=[welt_2]))
        self.assertEqual(ledger.field_slots[0].star, 2)
        welt_spike = dict(welt_2, star=3, star_probs={1: 0.02, 2: 0.38, 3: 0.60}, has_protagonist_halo=True)
        syncer.sync_from_perception(ledger, PerceptionContext(frame=None, resolution=(1920, 1080), detections=[welt_spike]))
        self.assertEqual(ledger.field_slots[0].star, 2, "Single halo-badge 2->3 spike must not lock 2-star to 3-star")

        # 3. shop_open=False on closed-shop prep board even when btn_buy_exp is present + gold single-digit truncation debounce
        bridge = CurrencyWarsBridge(lazy_vision=True, dry_run=True)
        try:
            self.assertTrue(bridge.query("equipment", name="追逐星辰").get("ok"))
            dets_closed = [
                {"class_name": "slot_front", "conf": 0.9, "box": [400 + i * 100, 420, 480 + i * 100, 520], "center": (440 + i * 100, 470)}
                for i in range(4)
            ] + [
                {"class_name": "slot_bench", "conf": 0.9, "box": [320 + i * 100, 740, 400 + i * 100, 840], "center": (360 + i * 100, 790)}
                for i in range(4)
            ] + [
                {"class_name": "btn_battle", "conf": 0.92, "box": [1620, 830, 1840, 920], "center": (1730, 875), "ocr_text": "出战"},
                {"class_name": "btn_buy_exp", "conf": 0.9, "box": [230, 860, 360, 1040], "center": (295, 950)},
                {"class_name": "num_gold", "conf": 0.9, "box": [1260, 950, 1340, 995], "center": (1300, 972), "extracted_value": 69, "ocr_text": "69"},
            ]
            ctx_closed = PerceptionContext(resolution=(1920, 1080), detections=dets_closed, ocr_tokens=[{"text": "出战", "box": [1620, 830, 1840, 920], "center": (1730, 875)}], all_ocr_text="出战")
            snap1 = bridge._build_snapshot(ctx=ctx_closed, report={"all_slots": []}, source="test", latency_ms={"total": 5.0}, annotated_image=None, with_hints=False, run_ocr=True)
            self.assertFalse(bool(snap1.hud.get("shop_open")), "Closed-shop prep board with btn_buy_exp must report shop_open=False")
            self.assertEqual(snap1.hud.get("gold"), 69)

            # Next frame during rapid reroll truncates 69 -> 6: single glitch frame must be debounced!
            ctx_glitch = PerceptionContext(resolution=(1920, 1080), detections=dets_closed[:-1] + [{"class_name": "num_gold", "conf": 0.9, "box": [1260, 950, 1340, 995], "center": (1300, 972), "extracted_value": 6, "ocr_text": "6"}], all_ocr_text="出战")
            snap2 = bridge._build_snapshot(ctx=ctx_glitch, report={"all_slots": []}, source="test", latency_ms={"total": 5.0}, annotated_image=None, with_hints=False, run_ocr=True)
            self.assertTrue(bool(snap2.hud.get("gold_debounced")))
            self.assertEqual(snap2.hud.get("raw_ocr_gold"), 6)
            self.assertEqual(snap2.hud.get("gold"), 69)

            # 4. modal.cards auto-enriches unknown equipment names & effect from OCR catalog
            dets_modal = [
                {"class_name": "slot_shop", "conf": 0.9, "name": "unknown", "box": [360, 300, 620, 700], "center": (490, 500), "ocr_text": "追逐星辰\n暴击率提升"},
                {"class_name": "slot_shop", "conf": 0.9, "name": "unknown", "box": [840, 300, 1100, 700], "center": (970, 500), "ocr_text": "未唱名面具\n伤害提升"},
                {"class_name": "btn_confirm", "conf": 0.9, "box": [860, 880, 1060, 940], "center": (960, 910), "ocr_text": "确认选择"},
            ]
            ctx_modal = PerceptionContext(resolution=(1920, 1080), detections=dets_modal, all_ocr_text="进阶武装箱 追逐星辰 未唱名面具 确认选择")
            with patch("core.agent_bridge.runtime.MultiModalScorer.evaluate_state", side_effect=lambda sid, _c: 0.96 if sid == StateID.SPECIAL_MULTI_SELECT else 0.0):
                snap_m = bridge._build_snapshot(ctx=ctx_modal, report={"all_slots": []}, source="test", latency_ms={"total": 5.0}, annotated_image=None, with_hints=False, run_ocr=True)
            mcards = snap_m.modal.get("cards") or []
            self.assertEqual(mcards[0].get("name"), "追逐星辰")
            self.assertEqual(mcards[0].get("name_source"), "ocr_catalog")
            self.assertEqual(mcards[1].get("name"), "未唱名面具")

            # 5. Long Boss combat OCR fallback promotes unknown Sam frame to combat/in_combat
            self.assertTrue(bridge._matches_combat_ocr_fallback("「星核猎手」萨姆 总伤害 128400 敌方行动中", dets=[], confirm_det=None))
            self.assertFalse(bridge._matches_combat_ocr_fallback("胜利 结算 总伤害 128400 下一页", dets=[], confirm_det=None))

            # 6. protagonist_select exposes live mini_board handles (mini:i) and refreshes matching role coords
            dets_proto = [
                {"class_name": "slot_front", "conf": 0.9, "box": [922, 438, 1002, 518], "center": (962, 478), "name": ""},
                {"class_name": "slot_front", "conf": 0.9, "box": [700, 620, 780, 700], "center": (740, 660), "name": "千冶·刃"},
                {"class_name": "slot_shop", "conf": 0.9, "box": [500, 220, 740, 560], "center": (620, 390)},
                {"class_name": "slot_shop", "conf": 0.9, "box": [1180, 220, 1420, 560], "center": (1300, 390)},
            ]
            ctx_proto = PerceptionContext(resolution=(1920, 1080), detections=dets_proto)
            with patch("core.agent_bridge.runtime.MultiModalScorer.evaluate_state", side_effect=lambda sid, _c: 0.98 if sid == StateID.PROTAGONIST_SELECT else 0.0):
                snap_p = bridge._build_snapshot(ctx=ctx_proto, report={"all_slots": []}, source="test", latency_ms={"total": 5.0}, annotated_image=None, with_hints=False, run_ocr=False)
            mini = snap_p.modal.get("mini_board") or []
            self.assertEqual(len(mini), 1)
            self.assertEqual(mini[0].get("handle"), "mini:0")
            self.assertEqual(mini[0].get("name"), "千冶·刃")
            self.assertEqual(mini[0].get("center"), [740, 660])

            # 7. open_train_shop auto-closes regular shop first; roll_and_buy uses 1-5 + D hotkeys; buy_exp falls back to F
            keys_pressed = []
            bridge._executor = types.SimpleNamespace(
                is_fused=False,
                press_key=lambda vk: (keys_pressed.append(vk), {"skipped": False})[1],
            )
            bridge._check_foreground_for_live_input = lambda _a, _d: None
            bridge._has_live_frame_source = lambda: False
            bridge._last_snapshot = {
                "ok": True,
                "hud": {"shop_open": True, "is_modal": False, "shop_surface": "regular_shop", "gold": 20},
                "shop": [
                    {"handle": "shop:0", "index": 0, "name": "佩拉", "cost": 1, "empty": False, "center": [500, 900]},
                    {"handle": "shop:1", "index": 1, "name": "阿格莱雅", "cost": 1, "empty": False, "center": [700, 900]},
                ],
            }
            bridge._handle_targets = {
                "btn:gold": {"handle": "btn:gold", "center": [1300, 972]},
                "btn:special_shop": {"handle": "btn:special_shop", "center": [260, 120]},
                "btn:battle": {"handle": "btn:battle", "center": [1730, 875]},
                "refresh:0": {"handle": "refresh:0", "center": [1500, 900]},
            }
            # roll_and_buy buys slot 1 via key '2' (0x32), presses 'D' (0x44), observes next page and stops on hit/max_rolls
            next_page = {
                "ok": True,
                "hud": {"shop_open": True, "is_modal": False, "shop_surface": "regular_shop", "gold": 17},
                "shop": [{"handle": "shop:0", "index": 0, "name": "瓦尔特", "cost": 5, "empty": False, "center": [500, 900]}],
            }
            bridge.observe = lambda **_k: next_page
            with patch("core.agent_bridge.runtime.time.sleep", return_value=None):
                rb_res = bridge._act_roll_and_buy({"targets": ["阿格莱雅", "瓦尔特"], "max_rolls": 1, "min_gold": 0}, False)
            self.assertTrue(rb_res.ok)
            self.assertEqual(rb_res.detail.get("rolls_done"), 1)
            self.assertEqual(rb_res.detail.get("bought_count"), 2)
            self.assertEqual(keys_pressed, [0x32, 0x44, 0x31])

            # buy_exp with shop closed (no btn:buy_exp) falls back to hotkey F (0x46)
            keys_pressed.clear()
            bridge._last_snapshot = {"ok": True, "hud": {"phase": "prep", "shop_open": False, "is_modal": False, "auto_combat": False}}
            bridge.ledger.current_gold = 20
            with patch("core.agent_bridge.runtime.time.sleep", return_value=None):
                exp_f = bridge._act_buy_exp({"times": 2}, False)
            self.assertTrue(exp_f.ok)
            self.assertEqual(exp_f.detail.get("hotkey"), "f")
            self.assertEqual(keys_pressed, [0x46, 0x46])

            # open_train_shop auto-closes regular shop before clicking btn:special_shop
            clicks = []
            bridge._last_snapshot = {"ok": True, "hud": {"shop_open": True, "shop_surface": "regular_shop"}, "shop": [{"handle": "shop:0"}]}
            with patch("core.agent_bridge.runtime.click_target", side_effect=lambda _ex, t, ctx=None: (clicks.append(t.get("handle")), True)[1]), \
                 patch("core.agent_bridge.runtime.time.sleep", return_value=None):
                ts_res = bridge._act_open_train_shop({}, False)
            self.assertTrue(ts_res.ok)
            self.assertTrue(ts_res.detail.get("auto_closed_regular_shop"))
            self.assertEqual(clicks, ["btn:gold", "btn:special_shop"])
        finally:
            bridge.close()

    def test_p1_p2_p3_audit_fixes_regression(self):
        from unittest.mock import patch
        from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
        from core.decision.mechanics.ledger_sync import _has_protagonist_halo
        from core.infra.action import ActionExecutor, ClickMode, EmergencyAbortException
        from core.infra.geometry import CoordinateTransformer, WindowGeometry
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        from cw_sim.environment import StandaloneCurrencyWarEnv
        from cw_sim.schemas import SimUnit

        # P1-1: 58-dim feature #57 plane2_hp_pivot_urgency responds to low HP in plane 2 (no longer stuck at 0.0)
        fe = LineupFeatureExtractor()
        idx_piv = FEATURE_NAMES.index("plane2_hp_pivot_urgency")
        vec_low = fe.extract_candidate_features(
            ["阿格莱雅"], [], "风堇",
            stage_plane=2, hp=25, gold=30, current_pop=5, max_pop=6,
        )
        vec_high = fe.extract_candidate_features(
            ["阿格莱雅"], [], "风堇",
            stage_plane=2, hp=90, gold=30, current_pop=5, max_pop=6,
        )
        self.assertGreater(float(vec_low[idx_piv]), 0.5)
        self.assertEqual(float(vec_high[idx_piv]), 0.0)

        # P1-2: _has_protagonist_halo queries GLOBAL_MATCH_STATE.get_roles_with_protagonist_halo()
        with patch.object(type(GLOBAL_MATCH_STATE), "get_roles_with_protagonist_halo", return_value={"瓦尔特"}):
            self.assertTrue(_has_protagonist_halo("瓦尔特"))
            self.assertFalse(_has_protagonist_halo("佩拉"))

        # P1-4: ActionExecutor rejects deprecated BACKGROUND_MSG and park_cursor_safely checks guard_kill_switch
        ex = ActionExecutor(dry_run=True, require_foreground=False)
        rec_bg = ex.click(100, 100, mode=ClickMode.BACKGROUND_MSG)
        self.assertTrue(rec_bg.get("skipped"))
        self.assertEqual(rec_bg.get("reason"), "background_msg_deprecated")

        ex_live = ActionExecutor(dry_run=False, require_foreground=False)
        with patch.object(ex_live, "guard_kill_switch", side_effect=EmergencyAbortException("abort")):
            with self.assertRaises(EmergencyAbortException):
                ex_live.park_cursor_safely(hwnd=1)

        # P2-4: HTTP agent router query limit allows up to 500 (not truncated at 200)
        from api.routers.agent import AgentBridgeService
        svc = AgentBridgeService(engine_service=None, persist_feed=False)
        seen_lim = {}
        svc._bridge = types.SimpleNamespace(query=lambda *a, **k: (seen_lim.update(k), {"ok": True})[1])
        res_q = svc.query({"kind": "strategy", "limit": 350, "offset": 0})
        self.assertTrue(res_q.get("ok"))
        self.assertEqual(seen_lim.get("limit"), 350)

        # P2-5: CLI _backend_client treats reachable=False as absent
        from core.agent_bridge.cli import _backend_client
        with patch("core.agent_bridge.cli._active_backend", return_value={"mode": "unified_api", "reachable": False, "host": "127.0.0.1", "port": 18765}):
            self.assertIsNone(_backend_client(types.SimpleNamespace(host="127.0.0.1", port=18765)))

        # P2-8: capture_to_client scales capture coords into window pixels before subtracting borders
        geom = WindowGeometry(
            hwnd=1, win_rect=(100, 100, 2036, 1227), cli_rect=(0, 0, 1920, 1080),
            client_origin=(108, 138), desktop_size=(2560, 1600), dwm_rect=(107, 100, 2029, 1219),
        )
        # 1.5x DPI-scaled capture (2904x1691) of 1936x1127 window frame: top client point (100, 20) -> win (108, 58) -> cap (162.0, 87.0)
        cx_dpi, cy_dpi = CoordinateTransformer.capture_to_client(162.0, 87.0, geom, cap_w=2904, cap_h=1691)
        self.assertLessEqual(abs(cx_dpi - 100), 2)
        self.assertLessEqual(abs(cy_dpi - 20), 2)

        # P2-10: cw_sim enforces season_rules.yaml aliases & category constraints (e.g. 病毒防火墙Max -> 银狼 only)
        env = StandaloneCurrencyWarEnv()
        env.field_units = [SimUnit(uid=901, role_name="阿格莱雅", cost=1, star=1, zone="front", slot_idx=0)]
        env.bag_items = ["病毒防火墙Max"]
        self.assertFalse(env.equip_bag_item(0, 901))
        # unique_per_unit also blocks equipping base + ·特权 variant on the same unit
        env.field_units[0].equipped_items = ["绝对热量"]
        env.bag_items = ["绝对热量·特权"]
        self.assertFalse(env.equip_bag_item(0, 901))


if __name__ == "__main__":
    unittest.main()
