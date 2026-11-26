# -*- coding: utf-8 -*-
"""
tests/integration/test_studio_routes.py - Web Data Studio (/studio & /api/studio/*) 集成测试
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def studio_client(tmp_path: Path):
    from web.server import app

    data_dir = tmp_path / "data"
    gallery_dir = tmp_path / "gallery"
    (gallery_dir / "characters").mkdir(parents=True)
    data_dir.mkdir(parents=True)

    (data_dir / "characters.json").write_text(
        json.dumps([{"name": "大黑塔", "cost": 5, "position": "后排", "base_score": 160}], ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "bonds.json").write_text(
        json.dumps([{"name": "智识", "type": "multi", "base_weight": 50}], ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "equipment.json").write_text(
        json.dumps([{"name": "反重力皮靴", "category": "进阶", "weight": 3.0}], ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "character_alias.json").write_text(
        json.dumps({"dht": "大黑塔"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "season_rules.yaml").write_text(
        yaml.safe_dump(
            {
                "bond_special_interactions": [{"id": "keep_me", "desc": "不可被覆盖"}],
                "partners": {},
                "high_cost_support_roles": [],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    (gallery_dir / "characters" / "dht_v1.png").write_bytes(b"fake")

    old_root = app.config.get("STUDIO_PROJECT_ROOT")
    app.config["STUDIO_PROJECT_ROOT"] = tmp_path
    app.config["TESTING"] = True
    try:
        with app.test_client() as client:
            yield client, tmp_path
    finally:
        app.config["STUDIO_PROJECT_ROOT"] = old_root


def test_studio_page_and_dynamic_bootstrap(studio_client):
    client, tmp_path = studio_client

    r_page = client.get("/studio")
    assert r_page.status_code == 200
    html = r_page.data.decode("utf-8")
    assert "模板库别名映射" in html
    assert "user_account_profile" not in html

    # 首次读取：1 名角色
    b1 = client.get("/api/studio/bootstrap").get_json()
    assert b1["success"] is True
    assert [c["name"] for c in b1["characters"]] == ["大黑塔"]
    assert "dht_v1" in b1["gallery_files"]["characters"]

    # 动态修改磁盘数据库后再次请求，前端立刻看到最新角色（零硬编码）
    (tmp_path / "data" / "characters.json").write_text(
        json.dumps(
            [
                {"name": "大黑塔", "cost": 5, "position": "后排", "base_score": 160},
                {"name": "黄泉", "cost": 5, "position": "后排", "base_score": 155},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    b2 = client.get("/api/studio/bootstrap").get_json()
    assert [c["name"] for c in b2["characters"]] == ["大黑塔", "黄泉"]


def test_aliases_flat_schema_gallery_sync_and_conflict_guard(studio_client):
    client, tmp_path = studio_client

    # 1. 正常保存：同时写入 data/character_alias.json 与 gallery/character_alias.json
    r_ok = client.post(
        "/api/studio/config/aliases",
        json={"alias_to_canonical": {"dht": "大黑塔", "fgp": "反重力皮靴", "empty1": "空"}},
    )
    assert r_ok.status_code == 200
    assert r_ok.get_json()["synced_gallery"] is True

    saved_data = json.loads((tmp_path / "data" / "character_alias.json").read_text(encoding="utf-8"))
    saved_gallery = json.loads((tmp_path / "gallery" / "character_alias.json").read_text(encoding="utf-8"))
    assert saved_data == {"dht": "大黑塔", "fgp": "反重力皮靴", "empty1": "空"}
    assert saved_gallery == saved_data

    # 2. 大小写冲突拦截：返回 400
    r_conflict = client.post(
        "/api/studio/config/aliases",
        json={"alias_to_canonical": {"dht": "大黑塔", "DHT": "黄泉"}},
    )
    assert r_conflict.status_code == 400
    assert "别名冲突" in r_conflict.get_json()["error"]


def test_partners_preserves_season_rules_other_keys(studio_client):
    client, tmp_path = studio_client

    r = client.post(
        "/api/studio/config/partners",
        json={
            "partner_variants": {
                "by_variant_id": {
                    "feifeihu_1": {
                        "partner_name": "绯绯狐",
                        "display_label": "绯绯狐1号",
                        "effect_keywords": ["绯绯狐", "利息上限"],
                        "decision_profile": "economy",
                    }
                }
            },
            "high_cost_support_roles": ["知更鸟", "星期日"],
        },
    )
    assert r.status_code == 200

    sr = yaml.safe_load((tmp_path / "data" / "season_rules.yaml").read_text(encoding="utf-8"))
    assert sr["high_cost_support_roles"] == ["知更鸟", "星期日"]
    assert sr["bond_special_interactions"] == [{"id": "keep_me", "desc": "不可被覆盖"}]


def test_stages_overrides_export_zip_and_csrf(studio_client):
    client, tmp_path = studio_client

    # 非法阶段格式拦截
    r_bad_stage = client.post("/api/studio/config/stages", json={"supply_stages": ["bad"]})
    assert r_bad_stage.status_code == 400

    # 合法阶段保存
    r_stage = client.post(
        "/api/studio/config/stages",
        json={"supply_stages": ["2-3", "1-3"], "boss_stages": ["1-6"], "encounter_stages": []},
    )
    assert r_stage.status_code == 200
    assert client.get("/api/studio/config/stages").get_json()["data"]["supply_stages"] == ["1-3", "2-3"]

    # 合法替代规则保存为 YAML
    r_ov = client.post(
        "/api/studio/config/overrides",
        json={
            "rules": [
                {
                    "rule_id": "test_rule_1",
                    "enabled": True,
                    "priority": 10,
                    "when": {"partner_names": ["绯绯狐"]},
                    "overrides": {"gold_floor_override": 60},
                }
            ]
        },
    )
    assert r_ov.status_code == 200
    ov_yaml = yaml.safe_load((tmp_path / "data" / "special_overrides.yaml").read_text(encoding="utf-8"))
    assert ov_yaml["rules"][0]["rule_id"] == "test_rule_1"

    # 非法规则拦截
    r_bad_ov = client.post("/api/studio/config/overrides", json={"rules": [{"rule_id": ""}]})
    assert r_bad_ov.status_code == 400

    # 导出 ZIP
    r_zip = client.get("/api/studio/export_zip")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.data), "r") as zf:
        names = set(zf.namelist())
        assert "character_alias.json" in names
        assert "special_overrides.yaml" in names

    # 跨站 CSRF 拦截
    r_csrf = client.post(
        "/api/studio/config/stages",
        json={"supply_stages": ["1-3"]},
        headers={"Origin": "https://evil.example.com"},
    )
    assert r_csrf.status_code == 403


def test_scorer_page_and_api_all(studio_client):
    client, _ = studio_client

    r_page = client.get("/scorer")
    assert r_page.status_code == 200
    html = r_page.data.decode("utf-8")
    assert "投资环境" in html and "投资策略" in html and "主角光环" in html

    r_all = client.get("/api/scorer/all")
    assert r_all.status_code == 200
    payload = r_all.get_json()
    assert payload["success"] is True
    assert len(payload["characters"]) == 1
    assert len(payload["equipment"]) == 1


def test_danheng_twin_population_and_bond_select_substate(tmp_path: Path):
    from types import SimpleNamespace
    import numpy as np
    from core.decision.board_ledger import BoardLedger, count_effective_population
    from core.infra.action import ActionExecutor
    from core.state_machine.context import PerceptionContext
    from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode

    # 1. 双生同体人口去重：饮月(前排) + 腾荒(后排) + 知更鸟 = 2 人口（不是 3）
    fake_slots = [
        SimpleNamespace(is_occupied=True, role_name="丹恒·饮月"),
        SimpleNamespace(is_occupied=True, role_name="丹恒·腾荒"),
        SimpleNamespace(is_occupied=True, role_name="知更鸟"),
    ]
    assert count_effective_population(fake_slots) == 2

    # 2. 特殊多选子状态：丹恒 4 选 1 羁绊弹窗
    sp_db = tmp_path / "special_multi_select_weights.json"
    sp_db.write_text(
        json.dumps(
            {
                "danheng_bond_select": {
                    "candidate_bonds": ["羁绊甲", "羁绊乙", "羁绊丙", "羁绊丁"],
                    "by_bond": {
                        "羁绊甲": {"weight": 70},
                        "羁绊乙": {"weight": 90},
                        "羁绊丙": {"weight": 60},
                        "羁绊丁": {"weight": 50},
                    },
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ledger = BoardLedger()
    fake_policy = SimpleNamespace(target_main_bond="羁绊丙", special_overrides=None)
    node = SpecialMultiSelectStateNode(
        policy_engine=fake_policy,
        board_ledger=ledger,
        special_db_path=sp_db,
    )
    ctx = PerceptionContext(
        frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        detections=[
            {"class_name": "slot_shop", "box": [200, 400, 400, 600], "center": (300, 500), "ocr_text": "羁绊甲"},
            {"class_name": "slot_shop", "box": [500, 400, 700, 600], "center": (600, 500), "ocr_text": "羁绊乙"},
            {"class_name": "slot_shop", "box": [800, 400, 1000, 600], "center": (900, 500), "ocr_text": "羁绊丙"},
            {"class_name": "slot_shop", "box": [1100, 400, 1300, 600], "center": (1200, 500), "ocr_text": "羁绊丁"},
        ],
    )
    res = node.step(ctx, ActionExecutor(dry_run=True))
    assert res.success is True
    assert res.action_type == "special_danheng_bond_picked"
    # 羁绊丙命中当前目标主羁绊 (+100)，超过羁绊乙 (90)
    assert "羁绊丙" in res.message
    assert "丹恒·饮月" in ledger.get_empowered_synergy_roles().get("羁绊丙", set())


def test_chimera_garden_substate_stage_scoring_and_confirm_btn(tmp_path: Path):
    from types import SimpleNamespace
    import numpy as np
    from core.decision.board_ledger import BoardLedger
    from core.infra.action import ActionExecutor
    from core.state_machine.context import PerceptionContext
    from core.state_machine.match_state import GLOBAL_MATCH_STATE
    from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode

    ch_db = tmp_path / "chimera_garden_weights.json"
    ch_db.write_text(
        json.dumps(
            {
                "trigger_keywords": ["奇美拉", "奇美拉花园"],
                "default_weight": 60.0,
                "by_name": {
                    "打工奇美拉": {"weight": 80.0, "stage_weights": {"1-": 96.0, "3-": 50.0}},
                    "战神奇美拉": {"weight": 80.0, "stage_weights": {"1-": 55.0, "3-": 98.0}},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    node = SpecialMultiSelectStateNode(
        policy_engine=SimpleNamespace(special_overrides=None),
        board_ledger=BoardLedger(),
        chimera_db_path=ch_db,
    )

    def _make_ctx():
        return PerceptionContext(
            frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
            detections=[
                {"class_name": "slot_shop", "box": [300, 400, 520, 620], "center": (410, 510), "ocr_text": "打工奇美拉"},
                {"class_name": "slot_shop", "box": [620, 400, 840, 620], "center": (730, 510), "ocr_text": "战神奇美拉"},
                {"class_name": "btn_battle", "box": [820, 820, 1080, 900], "center": (950, 860), "ocr_text": "确认选择"},
                {"class_name": "btn_battle", "box": [1620, 900, 1860, 1000], "center": (1740, 950), "ocr_text": "出战"},
            ],
        )

    old_stage = GLOBAL_MATCH_STATE.stage
    try:
        # 1. 第一位面 1-2 -> 应选「打工奇美拉」(96 > 55) 并点击「确认选择」
        GLOBAL_MATCH_STATE.stage = "1-2"
        r1 = node.step(_make_ctx(), ActionExecutor(dry_run=True))
        assert r1.success is True
        assert r1.action_type == "special_chimera_garden_picked"
        assert "打工奇美拉" in r1.message

        # 2. 第三位面 3-2 -> 应选「战神奇美拉」(98 > 50) 并点击「确认选择」
        GLOBAL_MATCH_STATE.stage = "3-2"
        r2 = node.step(_make_ctx(), ActionExecutor(dry_run=True))
        assert r2.success is True
        assert r2.action_type == "special_chimera_garden_picked"
        assert "战神奇美拉" in r2.message
    finally:
        GLOBAL_MATCH_STATE.stage = old_stage


