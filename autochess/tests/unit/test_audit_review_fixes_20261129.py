# -*- coding: utf-8 -*-
"""
tests/unit/test_audit_review_fixes_20261129.py - 独立代码审阅所发现 P0-1 / P1-1..P1-6 / P2 缺陷的回归单测
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
YOLO_ROOT = ROOT.parent / "YOLO"
for p in (ROOT, YOLO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_p0_1_action_drag_null_hwnd_and_click_force_guard(monkeypatch):
    from core.infra.action import ActionExecutor, ClickMode

    ex = ActionExecutor(dry_run=False, require_foreground=False)
    sent = []
    monkeypatch.setattr(ex, "get_game_hwnd", lambda hwnd=None: None)
    monkeypatch.setattr(ex, "_send_inputs", lambda inputs: sent.append(inputs))

    # 1. drag() 在 require_foreground=False 且 h is None 时必须拦截，严禁裸拖桌面
    drag_rec = ex.drag((100, 200), (300, 400), is_capture_coords=True)
    assert drag_rec.get("skipped") is True
    assert drag_rec.get("reason") == "window_not_found"
    assert sent == []

    # 2. click(..., force=True) 在 dry_run=True 时同样必须走 get_game_hwnd / h is None 守卫
    ex_dry = ActionExecutor(dry_run=True, require_foreground=False)
    monkeypatch.setattr(ex_dry, "get_game_hwnd", lambda hwnd=None: None)
    monkeypatch.setattr(ex_dry, "_send_inputs", lambda inputs: sent.append(inputs))
    click_rec = ex_dry.click(500, 500, mode=ClickMode.PHYSICAL, force=True)
    assert click_rec.get("skipped") is True
    assert click_rec.get("reason") == "window_not_found"
    assert sent == []


def test_p1_1_resolve_view_path_working_to_autochess_fallback():
    from deep_metric.arcface_taxonomy import resolve_view_path

    # autochess/data/characters.json 真实存在，传入旧前缀 working/data/characters.json 必须回退命中
    resolved = resolve_view_path("working/data/characters.json")
    assert resolved.is_file()
    assert "autochess" in resolved.as_posix().lower()

    resolved_bs = resolve_view_path(r"working\data\characters.json")
    assert resolved_bs.is_file()


def test_p1_2_slot_metric_matcher_empty_slot_skips_prior_rerank(monkeypatch):
    from core.perception._recognizer import slot_metric_matcher as smm

    rerank_called = []
    monkeypatch.setattr(smm, "rerank_candidates_with_priors", lambda *a, **kw: rerank_called.append(True) or [])

    observed_calls = []

    class _FakeTracker:
        def observe(self, key, name, **kw):
            observed_calls.append((name, kw.get("empty")))
            return {"name": name, "empty": kw.get("empty"), "switched": False, "temporal_stabilized": False}

    owner = SimpleNamespace()
    monkeypatch.setattr(smm.SlotMetricMatcher, "ensure_temporal_tracker", classmethod(lambda cls, o: _FakeTracker()))
    det = {"class_name": "slot_front", "center": (500, 400), "empty_head_empty": True}
    q_res = [
        {"name": "empty", "similarity": 0.0, "empty_head_empty": True},
        {"name": "阿格莱雅", "similarity": 0.62},
    ]
    out = smm.SlotMetricMatcher.apply_structural_and_temporal(
        owner, det, q_res, None, None, 1920, 1080
    )
    assert rerank_called == [], "空槽位严禁触发 rerank_candidates_with_priors"
    assert out["top"]["name"] == "empty"
    assert observed_calls == [("empty", True)]


def test_p1_3_random_dice_synthesis_guard_in_bridge_and_engine():
    from core.agent_bridge.runtime import CurrencyWarsBridge

    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    bridge._handle_targets = {
        "bag:0": {"handle": "bag:0", "name": "幸运星", "box": [1680, 320, 1740, 380], "center": (1710, 350)},
        "front:0": {
            "handle": "front:0",
            "name": "阿格莱雅",
            "items": ["幸运星", "折叠小刀"],
            "box": [620, 360, 740, 480],
            "center": (680, 420),
        },
        "front:1": {
            "handle": "front:1",
            "name": "星期日",
            "items": ["幸运星"],
            "box": [780, 360, 900, 480],
            "center": (840, 420),
        },
    }
    # 已有 [幸运星, 折叠小刀] 时拖第 2 颗幸运星将合成随便骰子 -> 必须以 slot_not_empty 拦截
    blocked = bridge.execute("equip", {"bag": 0, "to": "front:0"})
    assert blocked["ok"] is False and blocked["reason"] == "slot_not_empty"
    # 仅有 [幸运星] 时拖第 2 颗幸运星合成随便骰子（合成后唯一装备）-> 放行
    allowed = bridge.execute("equip", {"bag": 0, "to": "front:1"})
    assert allowed["ok"] is True


def test_p1_5_rapid_ocr_explicit_use_cuda_false_no_silent_dml(monkeypatch):
    from rapid_ocr.ocr_engine import RapidOCREngine

    monkeypatch.setattr(
        RapidOCREngine,
        "_select_providers",
        classmethod(lambda cls, device=None, use_cuda=None: ["DmlExecutionProvider", "CPUExecutionProvider"]),
    )
    assert RapidOCREngine._resolve_runtime_dml(device="cuda", use_cuda=False) is False
    assert RapidOCREngine._resolve_runtime_dml(device="cpu", use_cuda=None) is False
    assert RapidOCREngine._resolve_runtime_dml(device="dml", use_cuda=False) is True

    monkeypatch.setattr(
        RapidOCREngine,
        "_select_providers",
        classmethod(lambda cls, device=None, use_cuda=None: ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    )
    use_cu, dev = RapidOCREngine._resolve_runtime_cuda(device="auto", use_cuda=None)
    assert use_cu is True and dev == "cuda"


def test_p1_6_direct_onnx_yolo_passes_cpu_threads_on_cpu(monkeypatch, tmp_path):
    from core.perception._recognizer import direct_onnx_yolo as doy

    captured = {}

    class _FakeInp:
        name = "images"
        type = "tensor(float)"
        shape = [1, 3, 736, 1280]

    class _FakeSess:
        def get_inputs(self):
            return [_FakeInp()]

    def _fake_create(path, device="auto", cpu_threads=None):
        captured["device"] = device
        captured["cpu_threads"] = cpu_threads
        return _FakeSess(), "CPUExecutionProvider"

    monkeypatch.setattr(doy, "create_ort_session", _fake_create)
    dummy = tmp_path / "m.onnx"
    dummy.write_bytes(b"0")
    runner = doy.DirectOnnxYoloRunner(dummy, device="cpu", cpu_threads=3)
    assert runner.active_provider == "CPUExecutionProvider"
    assert captured == {"device": "cpu", "cpu_threads": 3}


def test_p2_cli_overlay_clear_offline_clears_disk_feed(monkeypatch, tmp_path):
    from core.agent_bridge import cli as bridge_cli
    from core.agent_bridge import overlay_feed

    feed_file = tmp_path / "cw_overlay_feed.json"
    feed_file.write_text(json.dumps({"ok": True, "seq": 5, "entries": [{"thinking": "old"}]}), encoding="utf-8")
    monkeypatch.setattr(overlay_feed, "get_overlay_feed_path", lambda: feed_file)
    monkeypatch.setattr(bridge_cli, "_try_daemon_client", lambda args: None)

    rc = bridge_cli.main(["overlay", "clear"])
    assert rc == 0
    after = json.loads(feed_file.read_text(encoding="utf-8"))
    assert after["entries"] == [] and after["seq"] == 0
