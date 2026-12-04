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
    from fastapi.testclient import TestClient
    from api.server import create_app

    client = TestClient(create_app())
    assert client.get("/api/v1/system/health").status_code == 200
    assert client.get("/api/v1/agent/health").status_code == 200
    for route in ("/studio", "/role-classifier", "/bond-classifier", "/weights", "/equipment", "/special-rules"):
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} returned {resp.status_code}"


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
