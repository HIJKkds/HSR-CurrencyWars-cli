# -*- coding: utf-8 -*-
"""Unit tests for Plan B+A: S2 Structured Knowledge Base, Carry Dossiers,
Clean Strategic Logs, Milestone VLM Capture, Multi-Match Black-Box Stats,
Live Coach Guidance Bus, and Bridge/CLI wiring.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.agent_bridge import cli as bridge_cli
from core.agent_bridge.coach_monitor import (
    CoachMilestoneRecorder,
    apply_coach_guidance_to_policy,
    clean_strategic_log_lines,
    clear_coach_guidance,
    compute_blackbox_empirical_stats,
    list_recent_milestones,
    query_carry_dossier,
    query_s2_knowledge_base,
    read_clean_strategic_logs,
    read_coach_guidance,
    record_coach_match,
    write_coach_guidance,
)
from core.agent_bridge.runtime import CurrencyWarsBridge
from core.decision.currency_war_policy import CurrencyWarPolicyEngine


def test_s2_kb_and_carry_dossiers_integrity():
    kb_all = query_s2_knowledge_base()
    assert kb_all["ok"] is True
    assert len(kb_all["available_dossiers"]) >= 14
    assert "equipment_three_bucket_law" in kb_all["mechanics"]
    assert "guide_quality_warnings" in kb_all["mechanics"]
    assert "multimodal_vision_reading_guide" in kb_all["mechanics"]

    eq_sec = query_s2_knowledge_base("equipment_three_bucket_law")
    assert eq_sec["ok"] is True
    assert eq_sec["section"] == "equipment_three_bucket_law"
    assert eq_sec["data"]

    trap_sec = query_s2_knowledge_base("guide_quality_warnings")
    assert trap_sec["ok"] is True
    assert trap_sec["data"]

    listed = query_carry_dossier("")
    assert listed["ok"] is True
    assert listed["count"] >= 14

    hit = query_carry_dossier("阿格莱雅")
    assert hit["ok"] is True
    assert hit["dossier"]["carry"] == "阿格莱雅"


def test_clean_strategic_log_filters_combat_and_deduplicates(tmp_path: Path):
    raw_lines = [
        "2026-12-02 22:00:01 [INFO] uvicorn.access: GET /api/v1/engine/status 200 OK",
        "2026-12-02 22:00:02 [INFO] [combat] combat_running: 战斗自动进行中，等待回合结束",
        "2026-12-02 22:00:03 [INFO] [combat] combat_running: 战斗自动进行中，等待回合结束",
        "2026-12-02 22:00:04 [INFO] [unknown] idle: 画面过渡等待中",
        "2026-12-02 22:00:05 [INFO] [boss_preview] confirm: 局前3首领预告确认进入",
        "2026-12-02 22:00:06 [INFO] [shop_decision] buy: 购买核心主C 阿格莱雅 (cost=3)",
        "2026-12-02 22:00:07 [INFO] [shop_decision] buy: 购买核心主C 阿格莱雅 (cost=3)",
        "2026-12-02 22:00:08 [INFO] [shop_decision] buy: 购买核心主C 阿格莱雅 (cost=3)",
        "2026-12-02 22:00:09 [INFO] [CoachGuidance] 已热加载 LLM 教练指令: locked_carry=阿格莱雅",
        "2026-12-02 22:00:10 [INFO] [CoachMilestone] 已抓拍关键节点 boss_preview",
    ]
    cleaned_res = clean_strategic_log_lines(raw_lines, limit=20)
    cleaned = cleaned_res["lines"]
    assert cleaned_res["kept_lines"] == 4
    assert len(cleaned) == 4
    assert any("[boss_preview]" in line for line in cleaned)
    assert any("阿格莱雅" in line and "(×3)" in line for line in cleaned)
    assert any("[CoachGuidance]" in line for line in cleaned)
    assert any("[CoachMilestone]" in line for line in cleaned)
    assert not any("combat_running" in line for line in cleaned)
    assert not any("uvicorn" in line for line in cleaned)

    # Incremental byte cursor test
    log_file = tmp_path / "run.log"
    log_file.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    first = read_clean_strategic_logs(log_path=log_file, since_offset=0, limit=50)
    assert first["ok"] is True
    assert first["kept_lines"] == 4
    cursor = first["next_offset"]
    assert cursor > 0

    with log_file.open("a", encoding="utf-8") as fh:
        fh.write("2026-12-02 22:01:00 [INFO] [combat] combat_running: 仍在战斗\n")
        fh.write("2026-12-02 22:01:10 [INFO] [strategy_select] pick_card: 选择策略 经济扩张\n")

    second = read_clean_strategic_logs(log_path=log_file, since_offset=cursor, limit=50)
    assert second["ok"] is True
    assert second["kept_lines"] == 1
    assert "strategy_select" in second["lines"][0]
    assert second["next_offset"] > cursor


def test_milestone_recorder_captures_and_deduplicates(tmp_path: Path):
    rec = CoachMilestoneRecorder(root_dir=tmp_path)
    frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    cv2.putText(frame, "BOSS PREVIEW", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)

    e1 = rec.maybe_capture_milestone(frame, state_id="boss_preview", stage="1-1", hp=100, round_num=1, match_id="m_001")
    assert e1 is not None
    assert e1["key"] == "boss_preview"
    assert Path(e1["path"]).is_file()
    decoded = cv2.imread(e1["path"])
    assert decoded is not None
    assert decoded.shape[1] <= 1280

    # Duplicate boss_preview in the same match should be skipped
    e1_dup = rec.maybe_capture_milestone(frame, state_id="boss_preview", stage="1-1", hp=100, round_num=1, match_id="m_001")
    assert e1_dup is None

    # Stage 2-1 & low HP & settlement trigger once each
    e2 = rec.maybe_capture_milestone(frame, state_id="shop_decision", stage="2-1", hp=82, round_num=7, match_id="m_001")
    assert e2 is not None and e2["key"] == "stage_2_1"

    e3 = rec.maybe_capture_milestone(frame, state_id="shop_decision", stage="2-5", hp=38, round_num=11, match_id="m_001")
    assert e3 is not None and e3["key"] == "low_hp_alert"

    e4 = rec.maybe_capture_milestone(frame, state_id="settlement", stage="3-6", hp=44, round_num=18, match_id="m_001")
    assert e4 is not None and e4["key"] == "settlement"

    # Incremental query
    all_ms = list_recent_milestones(match_id="m_001", since_seq=0, root_dir=tmp_path)
    assert all_ms["latest_seq"] == 4
    assert len(all_ms["milestones"]) == 4

    inc_ms = list_recent_milestones(match_id="m_001", since_seq=2, root_dir=tmp_path)
    assert [m["key"] for m in inc_ms["milestones"]] == ["low_hp_alert", "settlement"]


def test_blackbox_match_memory_and_empirical_stats(tmp_path: Path):
    mem_path = tmp_path / "coach_match_memory.jsonl"
    stats_path = tmp_path / "coach_empirical_stats.json"

    r1 = record_coach_match(
        {
            "match_id": "match_001",
            "primary_carry": "阿格莱雅",
            "main_bond": "连击",
            "bosses": ["萨姆", "史瓦罗"],
            "affixes": ["敌方行动提前", "回合开始护盾"],
            "cleared": True,
            "rank_grade": "SSS",
            "final_hp": 85,
            "key_lessons": "阿格莱雅3输出装+双生存稳过萨姆",
        },
        memory_path=mem_path,
        stats_path=stats_path,
    )
    assert r1["ok"] is True
    assert r1["total_matches"] == 1

    r2 = record_coach_match(
        {
            "match_id": "match_002",
            "primary_carry": "阿格莱雅",
            "main_bond": "连击",
            "bosses": ["幻胧"],
            "affixes": ["敌方行动提前"],
            "cleared": False,
            "rank_grade": "B",
            "final_hp": 0,
            "failure_cause": "主C缺少第三件输出装",
            "key_lessons": "位面2未及时合第3件输出装导致DPS不足",
        },
        memory_path=mem_path,
        stats_path=stats_path,
    )
    assert r2["total_matches"] == 2
    assert stats_path.is_file()

    # Replace match_002 in place
    r2_upd = record_coach_match(
        {
            "match_id": "match_002",
            "primary_carry": "阿格莱雅",
            "main_bond": "连击",
            "bosses": ["幻胧"],
            "affixes": ["敌方行动提前"],
            "cleared": False,
            "rank_grade": "A",
            "final_hp": 0,
            "failure_cause": "缺少前排生存位",
            "key_lessons": "需要尽早补风堇/砂金",
        },
        memory_path=mem_path,
        stats_path=stats_path,
    )
    assert r2_upd["replaced"] is True
    assert r2_upd["total_matches"] == 2

    stats = compute_blackbox_empirical_stats(memory_path=mem_path)
    assert stats["total_matches"] == 2
    assert stats["overall"]["clear_rate"] == pytest.approx(0.5)
    assert stats["by_carry"]["阿格莱雅"]["n"] == 2
    assert stats["by_carry"]["阿格莱雅"]["wilson_lb"] < 0.5
    assert "阿格莱雅 | 敌方行动提前" in stats["by_carry_x_affix"]
    assert stats["top_failure_causes"]["缺少前排生存位"] == 1


def test_live_coach_guidance_applies_and_clears_on_real_policy_engine(tmp_path: Path):
    gpath = tmp_path / "coach_guidance.json"
    pe = CurrencyWarPolicyEngine()

    saved = write_coach_guidance(
        {
            "match_id": "m_live_1",
            "primary_carry": "阿格莱雅",
            "main_bond": "连击",
            "support_bonds": ["治疗", "护盾"],
            "preferred_roles": ["星期日", "风堇"],
            "forbidden_roles": ["卡芙卡"],
            "priority_items": ["武器大师", "风起之时"],
            "tempo_mode": "fast_8",
            "bosses_observed": ["萨姆"],
            "affixes_observed": ["回合开始护盾"],
            "reasoning": "锁阿格莱雅单核连击",
        },
        guidance_path=gpath,
    )
    assert saved["ok"] is True

    loaded = read_coach_guidance(guidance_path=gpath)
    assert loaded["active"] is True
    assert loaded["primary_carry"] == "阿格莱雅"

    res = apply_coach_guidance_to_policy(pe, loaded)
    assert res["applied"] is True
    assert pe.main_bond == "连击"
    assert isinstance(pe.client_override_characters, set)
    assert isinstance(pe.client_override_bonds, set)
    assert "阿格莱雅" in pe.client_override_characters
    assert "连击" in pe.client_override_bonds
    assert pe.tempo_mode == "fast_8"
    assert pe.get_locked_primary_carry() == "阿格莱雅"
    assert pe._is_role_preferred_override("星期日") is True
    assert pe._is_role_forbidden_override("卡芙卡") is True
    assert pe._is_role_forbidden_override("阿格莱雅") is False

    cleared = clear_coach_guidance(guidance_path=gpath)
    assert cleared["ok"] is True
    cleared_doc = read_coach_guidance(guidance_path=gpath)
    assert cleared_doc["active"] is False

    res_clear = apply_coach_guidance_to_policy(pe, cleared_doc)
    assert res_clear.get("cleared") is True
    assert pe._is_role_forbidden_override("卡芙卡") is False
    assert pe._is_role_preferred_override("星期日") is False


def test_bridge_and_cli_coach_endpoints(tmp_path: Path, monkeypatch):
    bridge = CurrencyWarsBridge(lazy_vision=True)

    kb_res = bridge.query("kb", name="mechanics")
    assert kb_res["ok"] is True

    dos_res = bridge.query("dossier", name="大黑塔")
    assert dos_res["ok"] is True and dos_res["dossier"]["carry"] == "大黑塔"

    # Isolate runtime files to tmp_path for coach subcommands
    import core.agent_bridge.coach_monitor as cm

    monkeypatch.setattr(cm, "get_coach_guidance_path", lambda: tmp_path / "coach_guidance.json")
    monkeypatch.setattr(cm, "get_match_memory_path", lambda: tmp_path / "coach_match_memory.jsonl")
    monkeypatch.setattr(cm, "get_empirical_stats_path", lambda: tmp_path / "coach_empirical_stats.json")
    rec_inst = CoachMilestoneRecorder(root_dir=tmp_path / "milestones")
    monkeypatch.setattr(cm, "get_milestone_recorder", lambda: rec_inst)
    monkeypatch.setattr(cm, "get_milestone_root", lambda: tmp_path / "milestones")

    # Capture explicit milestone from local image file
    img_path = tmp_path / "sample_boss.png"
    cv2.imwrite(str(img_path), np.full((720, 1280, 3), 80, dtype=np.uint8))
    cap_res = bridge.coach(
        "capture_milestone",
        {"tag": "boss_preview", "match_id": "m_bridge", "image_path": str(img_path)},
    )
    assert cap_res["ok"] is True
    assert Path(cap_res["entry"]["path"]).is_file()

    # Write guidance & record match & poll
    g_res = bridge.coach(
        "guide",
        {"match_id": "m_bridge", "primary_carry": "大黑塔", "main_bond": "智识", "tempo_mode": "fast_8"},
    )
    assert g_res["ok"] is True

    rec_res = bridge.coach(
        "record_match",
        {"match_id": "m_bridge", "primary_carry": "大黑塔", "cleared": True, "rank_grade": "SS", "final_hp": 70},
    )
    assert rec_res["ok"] is True and rec_res["total_matches"] == 1

    log_f = tmp_path / "agent_test.log"
    log_f.write_text("[shop_decision] buy: 购买 大黑塔\n[combat] combat_running: skip\n", encoding="utf-8")
    poll_res = bridge.coach("poll", {"match_id": "m_bridge", "log_path": str(log_f)})
    assert poll_res["ok"] is True
    assert poll_res["active_guidance"]["primary_carry"] == "大黑塔"
    assert len(poll_res["milestones"]["milestones"]) == 1
    assert poll_res["strategic_logs"]["kept_lines"] == 1
    assert poll_res["blackbox_overview"]["total_matches"] == 1

    # Verify CLI parser accepts all new subcommands cleanly
    parser = bridge_cli._build_parser()
    ns_kb = parser.parse_args(["query", "kb", "core_mechanics"])
    assert ns_kb.command == "query" and ns_kb.query_cmd == "kb"
    ns_dos = parser.parse_args(["query", "dossier", "阿格莱雅"])
    assert ns_dos.query_cmd == "dossier"
    ns_bb = parser.parse_args(["query", "blackbox-stats"])
    assert ns_bb.query_cmd == "blackbox-stats"
    ns_poll = parser.parse_args(["coach", "poll", "--since-seq", "2", "--since-offset", "128"])
    assert ns_poll.command == "coach" and ns_poll.coach_cmd == "poll" and ns_poll.since_seq == 2
    ns_guide = parser.parse_args(["coach", "guide", "--carry", "阿格莱雅", "--main-bond", "连击", "--forbid", "卡芙卡"])
    assert ns_guide.coach_cmd == "guide" and ns_guide.primary_carry == "阿格莱雅"
