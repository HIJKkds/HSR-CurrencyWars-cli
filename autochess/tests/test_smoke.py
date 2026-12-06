# -*- coding: utf-8 -*-
"""Compact full-stack contract & smoke regression suite covering all retained features."""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

AUTOCHESS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AUTOCHESS_ROOT.parent


@pytest.mark.contract
@pytest.mark.parametrize("mod", [
    "core.settings",
    "core.infra.geometry",
    "core.infra.game_window",
    "core.infra.capture",
    "core.infra.action",
    "core.infra.native_client",
    "core.perception.recognizer",
    "core.season.manager",
    "core.decision.currency_war_policy",
    "core.decision.lineup_model_scorer",
    "core.decision.board_ledger",
    "core.decision.match_rule_bus",
    "core.decision.equipment_engine",
    "core.state_machine.runner",
    "core.state_machine.match_quota",
    "core.state_machine.match_state",
    "core.state_machine.scorer",
    "core.state_machine.nodes.modal_guard",
    "core.agent_bridge.runtime",
    "core.agent_bridge.cli",
    "core.agent_bridge.protocol",
    "core.agent_bridge.coach_monitor",
    "core.agent_bridge.overlay_feed",
    "core.ml.feature_extractor",
    "core.ml.schema",
    "api.server",
    "web.studio_io",
    "deep_metric.metric_engine",
    "deep_metric.arcface_onnx",
    "rapid_ocr.ocr_engine",
    "cw_sim.environment",
    "cw_sim.combat_model",
    "cw_sim.agents",
    "cw_sim.cli",
    "tools.verify_data",
    "tools.verify_tools",
    "tools.season_harvester",
    "tools.debug.diagnose_state_machine",
])
def test_module_imports(mod: str):
    assert importlib.import_module(mod) is not None


@pytest.mark.unit
def test_native_client_contract():
    from core.infra import native_client as nc
    req = nc.encode_request("ping", {})
    dec = nc.decode_request(req)
    assert dec["op"] == "ping" and dec["v"] == nc.PROTOCOL_VERSION
    assert nc.DEFAULT_PIPE_NAME.startswith("\\\\.\\pipe\\")


@pytest.mark.unit
def test_protected_data_assets_intact():
    for rel in (
        "data/role_classifications.json",
        "data/bond_classifications.json",
        "data/ml/models/lineup_ranker.onnx",
        "data/ml/models/self_play_prior.json",
        "data/ml/models/modal_synergy_prior.json",
    ):
        assert (AUTOCHESS_ROOT / rel).exists(), f"Missing protected asset: {rel}"


@pytest.mark.integration
def test_fastapi_routes_and_workbenches():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.server import create_app

    client = TestClient(create_app())
    assert client.get("/api/v1/system/health").status_code == 200
    assert client.get("/api/v1/agent/health").status_code == 200
    # Legacy standalone HTML page routes have been retired (merged natively into Tauri React desktop)
    for retired in ("/studio", "/role-classifier", "/bond-classifier", "/weights", "/equipment", "/special-rules"):
        assert client.get(retired).status_code == 404, f"Retired HTML route {retired} should return 404"
    # All Studio & workbench JSON APIs remain available for the unified Tauri frontend
    for api_route in (
        "/api/studio/bootstrap",
        "/api/studio/config/account_profile",
        "/api/role-classifications",
        "/api/bond-classifications",
        "/api/weights",
        "/api/equipment",
        "/api/special-rule-notes",
    ):
        resp = client.get(api_route)
        assert resp.status_code == 200, f"API route {api_route} returned {resp.status_code}"


@pytest.mark.integration
def test_fastapi_authenticated_studio_cookie_and_origin_guard():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.server import create_app

    tok = "a" * 64
    client = TestClient(create_app(auth_token=tok))
    assert client.get("/api/v1/system/health").status_code == 200
    assert client.get("/api/v1/engine/status").status_code == 401
    assert client.get("/api/studio/bootstrap").status_code == 401
    # Authenticated Tauri X-CW-Token header unlocks both engine and Studio JSON APIs
    hdr = {"X-CW-Token": tok}
    assert client.get("/api/v1/engine/status", headers=hdr).status_code == 200
    assert client.get("/api/studio/bootstrap", headers=hdr).status_code == 200
    # Malicious Origin is still blocked (403) even with valid token
    assert client.post("/api/v1/engine/stop", headers={**hdr, "Origin": "https://evil.example"}).status_code == 403


@pytest.mark.unit
def test_cli_entrypoints():
    res = subprocess.run([sys.executable, str(REPO_ROOT / "cli_plugin" / "bridge.py"), "--help"], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0
    res2 = subprocess.run([sys.executable, str(AUTOCHESS_ROOT / "main.py"), "--help"], capture_output=True, text=True, timeout=15)
    assert res2.returncode == 0


@pytest.mark.unit
def test_core_logic_regression_guards():
    import numpy as np
    from core.decision.match_rule_bus import MatchRuleBus
    from core.decision.mechanics.equipment_catalog import _get_item_classification_cfg
    from core.decision.special_overrides import SpecialOverrideContext, SpecialOverrideRule
    from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
    from core.ml.schema import GuideLineupRecord, StageLineupSnapshot, StageRoleUnit
    from core.state_machine.match_state import GLOBAL_MATCH_STATE
    from core.state_machine.nodes.settlement_node import _SETTLEMENT_CONFIRM_KEYWORDS

    # 1. extract_batch must match extract_candidate_features on stage_plane & lock_context
    ext = LineupFeatureExtractor()
    lock_ctx = {"primary_carry": "白厄", "final_roles": ["白厄", "遐蝶"]}
    v1 = ext.extract_candidate_features(["白厄"], [], "遐蝶", stage_plane=2, lock_context=lock_ctx)
    vb = ext.extract_batch(["白厄"], [], ["遐蝶"], stage_plane=2, lock_context=lock_ctx)[0]
    assert np.allclose(v1, vb), "extract_batch diverged from extract_candidate_features"
    assert vb[FEATURE_NAMES.index("in_locked_guide_final")] == pytest.approx(1.0)

    # 2. Plane-2 stage fallback order: mid -> final -> early
    rec = GuideLineupRecord(
        post_id="p",
        early_stage=StageLineupSnapshot(stage="Early", front_roles=[StageRoleUnit(name="E")]),
        final_stage=StageLineupSnapshot(stage="Final", front_roles=[StageRoleUnit(name="F")]),
    )
    assert rec.get_stage_roles(2) == ["F"]

    # 3. MatchRuntimeState private bitmask proxies must not raise AttributeError
    for attr in ("_strategy_bitmask", "_synergy_bitmask", "_emblem_bitmask", "_field_role_bitmask"):
        assert isinstance(getattr(GLOBAL_MATCH_STATE, attr), int)

    # 4. Settlement accepts lobby/start/arbitrary non-battle buttons without whitelist lock, still blocks battle/empty OCR
    from core.state_machine.context import PerceptionContext
    from core.state_machine.nodes.settlement_node import SettlementStateNode
    assert {"下一页", "返回货币战争", "开始对局", "开始标准博弈"} <= set(_SETTLEMENT_CONFIRM_KEYWORDS)
    node = SettlementStateNode()
    class _DummyExec:
        def __init__(self): self.clicks = []
        def click_box(self, box, **kw): self.clicks.append(box); return True
    ex = _DummyExec()
    res_ok = node.step(PerceptionContext(detections=[{"class_name": "btn_confirm", "box": [10, 10, 110, 50], "ocr_text": "开始标准博弈"}]), ex)
    assert res_ok.action_type == "settlement_confirmed" and len(ex.clicks) == 1
    res_any = node.step(PerceptionContext(detections=[{"class_name": "btn_confirm", "box": [10, 10, 110, 50], "ocr_text": "任意结算按钮"}]), ex)
    assert res_any.action_type == "settlement_confirmed" and len(ex.clicks) == 2
    res_battle = node.step(PerceptionContext(detections=[{"class_name": "btn_battle", "box": [10, 10, 110, 50], "ocr_text": "出战"}]), ex)
    assert res_battle.action_type == "settlement_idle" and len(ex.clicks) == 2
    res_empty = node.step(PerceptionContext(detections=[{"class_name": "btn_confirm", "box": [10, 10, 110, 50], "ocr_text": ""}]), ex)
    assert res_empty.action_type == "settlement_ocr_hold" and len(ex.clicks) == 2

    # 5. MatchRuleBus plugin registry + SpecialOverrideRule unbounded None guard + equipment catalog alias
    bus = MatchRuleBus()
    bus.register_plugin("p_test", lambda ctx: {"roll_weight_mult": 1.5})
    assert bus.compile(extra={"active_plugins": ["p_test"]}).roll_weight_mult == pytest.approx(1.5)
    assert SpecialOverrideRule(rule_id="r", enabled=True).matches(SpecialOverrideContext(hp=None, gold=None, level=None))
    assert isinstance(_get_item_classification_cfg(), dict)

# ---------------------------------------------------------------------------
# P0/P1 稳定性回归：时序校准冻结设置回写 / SHM 读端健壮性 / FUSED 急停锁存闭环
# ---------------------------------------------------------------------------


class _FakeBenchRecognizer:
    """极速假识别器：用于验证 timing_calibrator 的冻结设置回写与校准入口。"""

    device = "cpu"
    prefer_onnx = True
    yolo_weights = ""
    yolo_model = None

    def __init__(self):
        self.calls = 0

    def recognize(self, frame, run_ocr: bool = False, run_metric: bool = False, skip_if_static: bool = True):
        self.calls += 1
        return {"detections": []}


@pytest.mark.unit
def test_timing_calibrator_rebinds_frozen_settings(tmp_path):
    import dataclasses

    from core.infra import timing_calibrator as tc
    from core.settings import GLOBAL_SETTINGS

    original_timing, original_capture = GLOBAL_SETTINGS.timing, GLOBAL_SETTINGS.capture
    try:
        # frozen dataclass 原地 setattr 会抛 FrozenInstanceError 并被静默吞掉（历史 P0：100% 空转）
        object.__setattr__(GLOBAL_SETTINGS, "timing",
                           dataclasses.replace(original_timing, runner_loop_tick_target_s = 0.5))
        assert GLOBAL_SETTINGS.timing.runner_loop_tick_target_s == pytest.approx(0.5)

        profile = tmp_path / "runtime_timing_profile.json"
        payload = tc.calibrate_and_apply_timing(_FakeBenchRecognizer(), profile_path = profile, force = True)
        assert payload is not None and profile.is_file()
        expected = float(payload["timing"]["runner_loop_tick_target_s"])
        # 关键断言：校准结果必须真的回写进 GLOBAL_SETTINGS（dataclasses.replace + 重绑）
        assert GLOBAL_SETTINGS.timing.runner_loop_tick_target_s != pytest.approx(0.5)
        assert GLOBAL_SETTINGS.timing.runner_loop_tick_target_s == pytest.approx(expected)
        assert GLOBAL_SETTINGS.capture.max_fps == int(payload["timing"]["capture_max_fps"])

        # 缓存命中路径同样必须重绑生效（frozen 实例绝不残留旧值）
        object.__setattr__(GLOBAL_SETTINGS, "timing",
                           dataclasses.replace(GLOBAL_SETTINGS.timing, runner_loop_tick_target_s = 0.62))
        cached = tc.calibrate_and_apply_timing(_FakeBenchRecognizer(), profile_path = profile)
        assert cached is not None
        assert GLOBAL_SETTINGS.timing.runner_loop_tick_target_s == pytest.approx(expected)
    finally:
        object.__setattr__(GLOBAL_SETTINGS, "timing", original_timing)
        object.__setattr__(GLOBAL_SETTINGS, "capture", original_capture)


@pytest.mark.unit
def test_timing_calibrator_env_signature_tracks_weight_file(tmp_path):
    import os

    from core.infra import timing_calibrator as tc

    class _Recognizer:
        device = "cpu"
        prefer_onnx = False
        yolo_model = None

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"abc")
    os.utime(weights, (1_600_000_000, 1_600_000_000))
    _Recognizer.yolo_weights = str(weights)
    first = tc.build_env_signature(_Recognizer())

    # 同名权重被替换（换模型）必须改变签名，否则会误复用旧校准结果
    weights.write_bytes(b"abcdef")
    os.utime(weights, (1_600_000_100, 1_600_000_100))
    second = tc.build_env_signature(_Recognizer())

    assert "wm=" in first
    assert first != second


@pytest.mark.unit
def test_timing_calibrator_stop_event_aborts_benchmark(tmp_path):
    import threading

    from core.infra import timing_calibrator as tc

    stop = threading.Event()
    stop.set()
    recognizer = _FakeBenchRecognizer()
    bench = tc._benchmark_recognizer(recognizer, stop_event = stop)
    assert bench.get("aborted") is True
    assert recognizer.calls == 0, "stop_event 已置位时基准测量必须立即中止，不得阻塞 stop().join(2s)"

    profile = tmp_path / "runtime_timing_profile.json"
    assert tc.calibrate_and_apply_timing(recognizer, profile_path = profile, stop_event = stop) is None
    assert not profile.exists()


@pytest.mark.unit
def test_runner_visual_transition_timeout_read_lazily():
    import inspect

    from core.state_machine.runner import CurrencyWarGameRunner

    # 默认值不得在 def 时固化，否则 timing_calibrator 的校准永远不生效
    params = inspect.signature(CurrencyWarGameRunner._wait_for_visual_transition).parameters
    assert params["timeout"].default is None


def _build_shm_buffer(*, seq: int = 2, width: int = 4, height: int = 2, stride: int = 16,
                      byte_len: int = 16, magic: int = 0) -> bytes:
    from core.infra import native_client as nc

    buf = bytearray(nc._SHM_HEADER_BYTES + byte_len)
    nc._SHM_HEADER_STRUCT.pack_into(buf, 0, nc._SHM_MAGIC if not magic else magic, seq,
                                    width, height, stride, byte_len)
    return bytes(buf)


@pytest.mark.unit
def test_native_client_shm_tear_retries_before_failing(monkeypatch):
    from core.infra import native_client as nc

    real_decode = nc._decode_shm_frame
    attempts = {"n": 0}

    def _flaky(view, *, expected_seq, byte_len, expected_geometry = None):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise nc._ShmTornFrame("torn")
        return real_decode(view, expected_seq = expected_seq, byte_len = byte_len,
                           expected_geometry = expected_geometry)

    buf = _build_shm_buffer()
    monkeypatch.setattr(nc, "_decode_shm_frame", _flaky)
    data = nc._read_shm_frame_bytes("shm_tear", 64, 2, 16, raw_buffer = buf, expected_geometry = (4, 2, 16))
    assert data == bytes(16) and attempts["n"] == 3, "撕裂后应先本地重读最多 2 次再成功"

    # 持续撕裂：重读耗尽后必须抛 NativeDataPlaneError，绝不无限重试/漏异常
    monkeypatch.setattr(nc, "_decode_shm_frame",
                        lambda *a, **k: (_ for _ in ()).throw(nc._ShmTornFrame("torn")))
    with pytest.raises(nc.NativeDataPlaneError):
        nc._read_shm_frame_bytes("shm_tear", 64, 2, 16, raw_buffer = buf, expected_geometry = (4, 2, 16))


@pytest.mark.unit
def test_native_client_shm_geometry_mismatch_rejected():
    from core.infra import native_client as nc

    buf = _build_shm_buffer(width = 4, height = 2, stride = 16)
    with pytest.raises(nc.NativeDataPlaneError):
        nc._read_shm_frame_bytes("shm_geo", 64, 2, 16, raw_buffer = buf, expected_geometry = (5, 2, 16))


@pytest.mark.unit
def test_native_client_shm_io_error_wrapped_and_cache_invalidated(monkeypatch):
    from core.infra import native_client as nc

    class _DummyMapping:
        closed = False

        def close(self):
            _DummyMapping.closed = True

    dummy = _DummyMapping()
    nc._SHM_CACHE.update({"name": "stale", "size": 64, "mm": dummy})
    monkeypatch.setattr(nc, "_open_shm_cached",
                        lambda *a, **k: (_ for _ in ()).throw(OSError(13, "denied")))
    with pytest.raises(nc.NativeDataPlaneError) as excinfo:
        nc._read_shm_frame_bytes("shm_io", 64, 2, 16)
    assert excinfo.value.reason == nc.REASON_IO_ERROR
    assert dummy.closed is True, "IO 异常必须失效并关闭共享内存映射缓存"
    assert nc._SHM_CACHE["mm"] is None and nc._SHM_CACHE["name"] == "" and nc._SHM_CACHE["size"] == 0


@pytest.mark.unit
def test_native_client_capture_frame_fallback_and_fused_reraise(monkeypatch):
    import base64

    from core.infra import native_client as nc

    client = nc.NativeDataPlaneClient("test_pipe", transport = object())
    prefer_shm_calls = []

    def _call(op, params = None):
        prefer_shm = bool((params or {}).get("prefer_shm"))
        prefer_shm_calls.append(prefer_shm)
        if prefer_shm:
            raise OSError(22, "bad address")
        return {"encoding": "bgra8_base64", "width": 2, "height": 1, "stride": 8,
                "bgra_b64": base64.b64encode(bytes(8)).decode("ascii")}

    monkeypatch.setattr(client, "call", _call)
    img = client.capture_frame(prefer_shm = True)
    assert (img.width, img.height, img.stride) == (2, 1, 8)
    assert prefer_shm_calls == [True, False], "SHM 链路 OSError 必须静默回退 Base64 管道"

    monkeypatch.setattr(client, "call",
                        lambda *a, **k: (_ for _ in ()).throw(
                            nc.NativeDataPlaneError("fused", reason = nc.REASON_FUSED)))
    with pytest.raises(nc.NativeDataPlaneError) as excinfo:
        client.capture_frame(prefer_shm = True)
    assert excinfo.value.reason == nc.REASON_FUSED, "FUSED 必须原样上抛，绝不回退"


@pytest.mark.unit
def test_native_hook_refuses_fallback_when_fused(monkeypatch):
    from core.infra import _native_hook as hook
    from core.infra.native_client import NativeDataPlaneError, REASON_FUSED

    class _FusedClient:
        def mouse_click(self, *_a, **_k):
            raise NativeDataPlaneError("急停已锁存", reason = REASON_FUSED)

        def mouse_drag(self, *_a, **_k):
            raise NativeDataPlaneError("急停已锁存", reason = REASON_FUSED)

    class _BrokenClient:
        def mouse_click(self, *_a, **_k):
            raise RuntimeError("pipe broken")

    monkeypatch.setattr(hook, "native_enabled", lambda: True)
    monkeypatch.setattr(hook, "get_native_client", lambda: _FusedClient())
    with pytest.raises(NativeDataPlaneError) as first:
        hook.native_click(10, 10)
    assert first.value.reason == REASON_FUSED
    with pytest.raises(NativeDataPlaneError) as second:
        hook.native_drag(1, 2, 3, 4)
    assert second.value.reason == REASON_FUSED

    # 非 FUSED 故障仍静默回退（原生数据面只是加速层，不得成为硬依赖）
    monkeypatch.setattr(hook, "get_native_client", lambda: _BrokenClient())
    assert hook.native_click(10, 10) is False


@pytest.mark.unit
def test_action_native_fused_latches_emergency_abort(monkeypatch):
    from core.infra import action as action_mod
    from core.infra.native_client import NativeDataPlaneError, REASON_FUSED

    def _fused(*_a, **_k):
        raise NativeDataPlaneError("急停已锁存", reason = REASON_FUSED)

    class _Client:
        def call(self, op, params = None):
            raise NativeDataPlaneError("急停已锁存", reason = REASON_FUSED)

    executor = action_mod.ActionExecutor(dry_run = True, require_foreground = False)
    executor.reset_abort()
    monkeypatch.setattr(action_mod, "native_enabled", lambda: True)
    monkeypatch.setattr(action_mod, "get_native_client", lambda: _Client())

    # 1) 底层 op 委托遇到 FUSED：锁存熔断 + EmergencyAbortException（绝不静默回退 SendInput）
    with pytest.raises(action_mod.EmergencyAbortException):
        executor._native_try("mouse_move", {"x": 1, "y": 2})
    assert executor.is_fused is True
    assert executor.fused_reason.startswith("native_fused:")

    # 2) 锁存后任何键鼠输入一律被拒绝（急停闭环）
    with pytest.raises(action_mod.EmergencyAbortException):
        executor.click(10, 10, force = True)
    executor.reset_abort()
    assert executor.is_fused is False

    # 3) PHYSICAL 点击路径上的 native_click FUSED 同样熔断（不再 sleep(0.5) 空转）
    executor.dry_run = False
    monkeypatch.setattr(action_mod, "native_click", _fused)
    monkeypatch.setattr(executor, "get_game_hwnd", lambda hwnd = None: 4242)
    monkeypatch.setattr(executor, "guard_kill_switch", lambda: None)
    with pytest.raises(action_mod.EmergencyAbortException):
        executor.click(100, 200)
    assert executor.is_fused is True
    assert "native_fused:" in executor.fused_reason


@pytest.mark.unit
@pytest.mark.skipif(sys.platform != "win32", reason = "Windows 命名共享内存读取仅在 win32 可用")
def test_native_client_shm_real_mapping_roundtrip():
    """真实命名共享内存：结构体偏移/几何交叉校验/几何不符失效缓存/持续撕裂必须报错。"""
    import mmap
    import os
    import struct
    import threading

    from core.infra import native_client as nc

    tag = "Local\\cw_shm_smoke_%d_%d" % (os.getpid(), threading.get_ident())
    writer = mmap.mmap(-1, 4096, tagname = tag, access = mmap.ACCESS_WRITE)
    try:
        writer[0:nc._SHM_HEADER_BYTES] = nc._SHM_HEADER_STRUCT.pack(nc._SHM_MAGIC, 2, 4, 2, 16, 16)
        writer[nc._SHM_HEADER_BYTES:nc._SHM_HEADER_BYTES + 16] = bytes(range(16))
        writer.flush()
        # 正常帧：seqlock 稳定 + 几何与 JSON 元数据一致 -> 原样返回像素
        data = nc._read_shm_frame_bytes(tag, 4096, 2, 16, expected_geometry = (4, 2, 16))
        assert data == bytes(range(16))
        assert nc._SHM_CACHE["mm"] is not None
        # 几何交叉校验不一致：必须拒绝并失效映射缓存
        with pytest.raises(nc.NativeDataPlaneError):
            nc._read_shm_frame_bytes(tag, 4096, 2, 16, expected_geometry = (8, 2, 16))
        assert nc._SHM_CACHE["mm"] is None, "几何不一致必须失效共享内存映射缓存"
        # seqlock 奇数（写者更新中）且持续撕裂：重读耗尽后必须报错，绝不返回半帧
        writer[8:16] = struct.pack("<Q", 3)
        writer.flush()
        with pytest.raises(nc.NativeDataPlaneError):
            nc._read_shm_frame_bytes(tag, 4096, 3, 16)
    finally:
        nc._invalidate_shm_cache("smoke_cleanup")
        writer.close()
