# -*- coding: utf-8 -*-
"""tests/integration/test_desktop_api.py - 桌面端 FastAPI 后端契约、游戏启动门禁与 Season 2 数据测试"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.schemas import GameProcessStatus
from api.server import create_app
from core.settings import GLOBAL_SETTINGS


@pytest.fixture(autouse=True)
def _restore_global_season_switches():
    orig_season = GLOBAL_SETTINGS.season
    yield
    object.__setattr__(GLOBAL_SETTINGS, "season", orig_season)


def _make_isolated_root(tmp_path: Path) -> Path:
    src = Path(__file__).resolve().parents[2]
    dst = tmp_path / "working"
    (dst / "data").mkdir(parents=True, exist_ok=True)
    (dst / "assets" / "seasons" / "season_2").mkdir(parents=True, exist_ok=True)
    for fname in (
        "characters.json",
        "bonds.json",
        "bond_tiers.json",
        "character_alias.json",
        "investment_environment_weights.json",
        "investment_strategy_weights.json",
        "user_account_profile.json",
    ):
        p = src / "data" / fname
        if p.exists():
            shutil.copy2(p, dst / "data" / fname)
    for rel in (
        "assets/seasons/active_season.yaml",
        "assets/seasons/season_2/manifest.json",
    ):
        p = src / rel
        if p.exists():
            shutil.copy2(p, dst / rel)
    return dst


def test_game_gate_blocks_start_and_capture_when_game_not_running(tmp_path: Path):
    root = _make_isolated_root(tmp_path)
    app = create_app(
        project_root=root,
        custom_game_probe=lambda: GameProcessStatus(
            detected=False,
            process_running=False,
            window_found=False,
            message="未检测到《崩坏：星穹铁道》，请先启动游戏",
            checked_at=1.0,
        ),
        enable_watcher=False,
    )
    with TestClient(app) as client:
        r_status = client.get("/api/v1/system/game-status")
        assert r_status.status_code == 200
        assert r_status.json()["detected"] is False

        r_eng = client.get("/api/v1/engine/status")
        assert r_eng.status_code == 200
        assert r_eng.json()["can_start"] is False

        r_start = client.post("/api/v1/engine/start", json={"dry_run": True})
        assert r_start.status_code == 409
        assert r_start.json()["detail"]["code"] == "GAME_NOT_RUNNING"

        r_cap = client.post("/api/v1/engine/capture")
        assert r_cap.status_code == 409
        assert r_cap.json()["detail"]["code"] == "GAME_NOT_RUNNING"


def test_season2_catalog_and_persistence(tmp_path: Path):
    root = _make_isolated_root(tmp_path)
    app = create_app(
        project_root=root,
        custom_game_probe=lambda: GameProcessStatus(
            detected=True,
            process_running=True,
            window_found=True,
            pid=1234,
            hwnd=9999,
            window_title="崩坏：星穹铁道",
            width=1920,
            height=1080,
            message="已检测到《崩坏：星穹铁道》(1920×1080)",
            checked_at=2.0,
        ),
        enable_watcher=False,
    )
    with TestClient(app) as client:
        cat = client.get("/api/v1/season/catalog").json()
        assert cat["season_id"] == "season_2"
        char_names = {c["name"] for c in cat["characters"]}
        assert "星神★阿哈" in char_names
        assert "不死途" in char_names
        assert "银狼LV.999" in char_names
        bond_names = {b["name"] for b in cat["bonds"]}
        assert "幻月游戏" in bond_names
        assert "欢愉" in bond_names
        env_titles = {e["title"] for e in cat["environments"]}
        assert "进化算法" in env_titles

        # Wishlist update
        r_w = client.put("/api/v1/season/wishlist", json={"heroes": ["星神★阿哈", "不死途"]})
        assert r_w.status_code == 200
        assert r_w.json()["heroes"] == ["星神★阿哈", "不死途"]

        # Weight update
        r_wt = client.patch(
            "/api/v1/season/weights",
            json={"kind": "environment", "updates": {"进化算法": 95}},
        )
        assert r_wt.status_code == 200
        updated_env = {i["title"]: i["weight"] for i in r_wt.json()["items"]}
        assert updated_env["进化算法"] == 95.0

        # Preferences (only light/dark & user-facing fields)
        r_pref = client.patch("/api/v1/preferences", json={"theme": "light", "auto_show_hud": False})
        assert r_pref.status_code == 200
        assert r_pref.json()["theme"] == "light"
        assert r_pref.json()["auto_show_hud"] is False

        # Tool switches
        r_sw = client.patch("/api/v1/tools/switches", json={"enable_wrench_guard": False})
        assert r_sw.status_code == 200
        assert r_sw.json()["enable_wrench_guard"] is False

        # Aliases CRUD
        r_al = client.put("/api/v1/season/aliases", json={"alias": "test_s2", "target": "不死途"})
        assert r_al.status_code == 200
        assert r_al.json()["aliases"]["test_s2"] == "不死途"
        r_del = client.delete("/api/v1/season/aliases/test_s2")
        assert r_del.status_code == 200
        assert "test_s2" not in r_del.json()["aliases"]

        # Config export / import / reset (user-facing only)
        r_exp = client.get("/api/v1/preferences/export")
        assert r_exp.status_code == 200
        exp_data = r_exp.json()
        assert set(exp_data.keys()) == {"schema_version", "preferences", "tools", "wishlist"}
        r_rst = client.post("/api/v1/preferences/reset")
        assert r_rst.status_code == 200
        assert r_rst.json()["preferences"]["theme"] == "dark"
        r_imp = client.post("/api/v1/preferences/import", json=exp_data)
        assert r_imp.status_code == 200
        assert r_imp.json()["preferences"]["theme"] == "light"

        # Report HTML & JSON export
        r_rep = client.post("/api/v1/tools/report/export?fmt=both")
        assert r_rep.status_code == 200
        assert r_rep.json()["exists"] is True

        # WebSocket bootstrap snapshot
        with client.websocket_connect("/ws/events") as ws:
            msg = ws.receive_json()
            assert msg["topic"] == "bootstrap"
            assert msg["data"]["game_status"]["detected"] is True
            assert msg["data"]["preferences"]["theme"] == "light"

        # Tauri WebView2 Private Network Access (PNA) preflight must return 200 OK (not 400 Disallowed CORS private-network)
        r_pna = client.options(
            "/api/v1/engine/start",
            headers={
                "Origin": "http://tauri.localhost",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert r_pna.status_code == 200, r_pna.text
        assert r_pna.headers.get("access-control-allow-private-network") == "true"
