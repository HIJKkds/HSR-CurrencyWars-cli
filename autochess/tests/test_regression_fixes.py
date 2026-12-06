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
        self.assertEqual(contract["query_kinds"]["count"], 18)
        self.assertIn("prior", contract["query_kinds"]["http_kinds"])
        self.assertEqual(len(contract["query_kinds"]["kinds"]), 18)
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


if __name__ == "__main__":
    unittest.main()
