# -*- coding: utf-8 -*-
"""
tests/unit/test_tea_break_state.py - 幕间茶歇 (StateID.TEA_BREAK) 判别、跨帧两步选择、状态打分与 Web Studio 接口测试
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, List, Tuple

import pytest

from core.decision.board_ledger import BoardLedger
from core.state_machine import (
    GLOBAL_MATCH_STATE,
    MultiModalScorer,
    PerceptionContext,
    StateID,
    TeaBreakStateNode,
    build_currency_war_state_machine,
    is_large_left_partner,
    reset_match_pipeline,
)
from core.state_machine.nodes.tea_break_node import score_tea_break_option
from web import studio_io


class _FakeExecutor:
    def __init__(self) -> None:
        self.clicks: List[Tuple[int, int]] = []

    def click(self, x: int, y: int) -> None:
        self.clicks.append((int(x), int(y)))


def _make_large_left_partner() -> dict[str, Any]:
    # 1920x1080 左侧大比例伙伴立绘：cx=360 (0.1875*W), w=480 (0.25*W), h=620 (0.574*H)
    return {
        "class_name": "slot_partner",
        "box": [120, 220, 600, 840],
        "center": (360, 530),
        "conf": 0.93,
    }


def _make_btn(
    box: List[int],
    ocr_text: str = "",
    class_name: str = "btn_battle",
) -> dict[str, Any]:
    cx = (box[0] + box[2]) // 2
    cy = (box[1] + box[3]) // 2
    return {
        "class_name": class_name,
        "box": box,
        "center": (cx, cy),
        "conf": 0.92,
        "ocr_text": ocr_text,
    }


def test_is_large_left_partner_geometry() -> None:
    assert is_large_left_partner(_make_large_left_partner(), 1920, 1080) is True
    # 棋盘小图标（宽 6% / 高 10%）不应误判为幕间茶歇
    small_icon = {"class_name": "slot_partner", "box": [40, 240, 150, 350], "center": (95, 295)}
    assert is_large_left_partner(small_icon, 1920, 1080) is False
    # 位于画面右侧的大框不应匹配
    right_partner = {"class_name": "slot_partner", "box": [1200, 200, 1700, 820], "center": (1450, 510)}
    assert is_large_left_partner(right_partner, 1920, 1080) is False


def test_scorer_detects_tea_break_and_excludes_conflicting_states() -> None:
    for btn_count in (0, 1, 2, 3):
        dets = [_make_large_left_partner()]
        for i in range(btn_count):
            dets.append(_make_btn([1100, 300 + i * 140, 1680, 400 + i * 140], ocr_text=f"选项{i}"))
        ctx = PerceptionContext(detections=dets, resolution=(1920, 1080))
        tb_score = float(MultiModalScorer.evaluate_state(StateID.TEA_BREAK, ctx))
        assert tb_score >= 0.95, f"btn_count={btn_count} should score TEA_BREAK >= 0.95"
        assert float(MultiModalScorer.evaluate_state(StateID.SETTLEMENT, ctx)) == 0.0
        assert float(MultiModalScorer.evaluate_state(StateID.LOBBY, ctx)) == 0.0
        assert float(MultiModalScorer.evaluate_state(StateID.BOSS_PREVIEW, ctx)) == 0.0
        assert float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx)) == 0.0


def test_scorer_rejects_tea_break_when_board_present() -> None:
    dets = [
        _make_large_left_partner(),
        {"class_name": "slot_bench", "box": [200, 850, 300, 950], "center": (250, 900)},
        _make_btn([1600, 900, 1850, 980], "出战"),
    ]
    ctx = PerceptionContext(detections=dets, resolution=(1920, 1080))
    assert float(MultiModalScorer.evaluate_state(StateID.TEA_BREAK, ctx)) == 0.0


def test_tea_break_advance_and_zero_btn_fallback_preserves_match_state() -> None:
    GLOBAL_MATCH_STATE.reset_for_new_match("test_tb")
    GLOBAL_MATCH_STATE.set_partner("姬奇猫", variant_id="jiqimao_1")
    GLOBAL_MATCH_STATE.update_hp(68)
    GLOBAL_MATCH_STATE.update_stage("2-4")

    ledger = BoardLedger()
    ledger.current_gold = 35
    node = TeaBreakStateNode(board_ledger=ledger)
    exe = _FakeExecutor()

    # 1. 单按钮「点击空白处继续」直接推进
    ctx_adv = PerceptionContext(
        detections=[_make_large_left_partner(), _make_btn([1450, 940, 1850, 1020], "点击空白处继续")],
        resolution=(1920, 1080),
    )
    r_adv = node.step(ctx_adv, exe)
    assert r_adv.success and r_adv.action_type == "tea_break_advance"
    assert exe.clicks[-1] == (1650, 980)
    # 绝不清空对局临时表与台账
    assert GLOBAL_MATCH_STATE.hp == 68
    assert GLOBAL_MATCH_STATE.partner is not None
    assert GLOBAL_MATCH_STATE.partner.name == "姬奇猫"
    assert ledger.current_gold == 35

    # 2. 无按钮过渡帧：前 2 帧等待，第 3 帧兜底轻点右下角空白处
    exe.clicks.clear()
    ctx_empty = PerceptionContext(detections=[_make_large_left_partner()], resolution=(1920, 1080))
    assert node.step(ctx_empty, exe).action_type == "tea_break_wait"
    assert node.step(ctx_empty, exe).action_type == "tea_break_wait"
    assert len(exe.clicks) == 0
    r_fb = node.step(ctx_empty, exe)
    assert r_fb.action_type == "tea_break_fallback_advance"
    assert len(exe.clicks) == 1
    assert exe.clicks[0][0] >= 1500 and exe.clicks[0][1] >= 900


def test_tea_break_two_frame_reactive_select_and_right_confirm(monkeypatch: pytest.MonkeyPatch) -> None:
    GLOBAL_MATCH_STATE.reset_for_new_match("test_tb_2frame")
    GLOBAL_MATCH_STATE.set_partner("姬奇猫", variant_id="jiqimao_1")
    GLOBAL_MATCH_STATE.update_hp(35)
    GLOBAL_MATCH_STATE.update_stage("2-5")
    GLOBAL_MATCH_STATE.set_main_bond("追击")
    GLOBAL_MATCH_STATE.set_secondary_bonds(("欢愉",))

    mock_cfg = {
        "confirm_x_ratio": 0.85,
        "zero_btn_fallback_frames": 3,
        "return_base_weight": 10.0,
        "default_option_weight": 50.0,
        "return_keywords": ("返回", "离开"),
        "confirm_keywords": ("确定", "确认"),
        "advance_keywords": ("点击空白处继续",),
        "by_option": {
            "TODO_占位示例": {"weight": 999.0},
            "回复生命浓咖": {
                "weight": 60.0,
                "aliases": ["浓咖"],
                "partner": "姬奇猫",
                "stage_weights": {"2-": 65.0},
                "state_rules": {
                    "low_hp_threshold": 50,
                    "low_hp_bonus": 30.0,
                    "preferred_bonds": ["追击"],
                    "preferred_bond_bonus": 10.0,
                },
            },
            "普通金币拿铁": {
                "weight": 72.0,
                "aliases": [],
                "partner": "姬奇猫",
                "stage_weights": {"2-": 72.0},
                "state_rules": {},
            },
        },
    }
    monkeypatch.setattr("core.state_machine.nodes.tea_break_node.load_tea_break_config", lambda: mock_cfg)

    # 验证 TODO_ 自动跳过且低血+主羁绊动态调权生效（65 + 30 + 10 = 105 > 72 > 10）
    sc_heal, title_heal, is_ret, _ = score_tea_break_option("回复生命浓咖", mock_cfg, match_state=GLOBAL_MATCH_STATE)
    assert not is_ret and title_heal == "回复生命浓咖" and sc_heal == pytest.approx(105.0)
    sc_todo, _, _, _ = score_tea_break_option("TODO_占位示例", mock_cfg, match_state=GLOBAL_MATCH_STATE)
    assert sc_todo == pytest.approx(50.0)

    node = TeaBreakStateNode()
    exe = _FakeExecutor()

    # Frame 1：出现「返回 + 2 个增益选项」，应选中「回复生命浓咖」中心 (1300, 450)
    opt_heal_box = [1000, 400, 1600, 500]
    opt_gold_box = [1000, 540, 1600, 640]
    opt_ret_box = [1000, 680, 1600, 780]
    ctx_f1 = PerceptionContext(
        detections=[
            _make_large_left_partner(),
            _make_btn(opt_heal_box, "回复生命浓咖"),
            _make_btn(opt_gold_box, "普通金币拿铁"),
            _make_btn(opt_ret_box, "返回"),
        ],
        resolution=(1920, 1080),
    )
    r1 = node.step(ctx_f1, exe)
    assert r1.success and r1.action_type == "tea_break_select_option"
    assert exe.clicks[-1] == (1300, 450)
    assert node._pending_option is not None

    # Frame 2A（无独立确定框，原选项框仍在）：按框内右侧 x1 + 0.85 * w = 1510, cy = 450 兜底确认
    r2 = node.step(ctx_f1, exe)
    assert r2.success and r2.action_type == "tea_break_confirm_option"
    assert exe.clicks[-1] == (1510, 450)
    assert node._pending_option is None

    # Frame 1 再次选 + Frame 2B 出现明确 OCR「确定」窄按钮：直接点击该确定按钮
    node.step(ctx_f1, exe)
    ctx_f2_btn = PerceptionContext(
        detections=[
            _make_large_left_partner(),
            _make_btn(opt_heal_box, "回复生命浓咖"),
            _make_btn([1460, 415, 1580, 485], "确定"),
            _make_btn(opt_ret_box, "返回"),
        ],
        resolution=(1920, 1080),
    )
    r2b = node.step(ctx_f2_btn, exe)
    assert r2b.success and r2b.action_type == "tea_break_confirm_option"
    assert exe.clicks[-1] == (1520, 450)
    assert node._pending_option is None


def test_tea_break_registered_in_state_machine_and_studio_io_roundtrip() -> None:
    sm = build_currency_war_state_machine(dry_run=True)
    assert StateID.TEA_BREAK in sm.nodes
    tb_node = sm.nodes[StateID.TEA_BREAK]
    tb_node._pending_option = {"matched_title": "测试"}
    tb_node._zero_btn_streak = 2
    reset_match_pipeline("test_reset", state_machine=sm)
    assert tb_node._pending_option is None
    assert tb_node._zero_btn_streak == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "data").mkdir(parents=True, exist_ok=True)
        payload = {
            "confirm_x_ratio": 0.86,
            "zero_btn_fallback_frames": 2,
            "return_base_weight": 10.0,
            "default_option_weight": 55.0,
            "by_option": {
                "回复生命": {
                    "weight": 78.0,
                    "aliases": ["回血"],
                    "partner": "姬奇猫",
                    "stage_weights": {"1-": 70.0, "2-": 85.0},
                    "state_rules": {
                        "low_hp_threshold": 45,
                        "low_hp_bonus": 25.0,
                        "preferred_bonds": ["追击"],
                        "preferred_bond_bonus": 12.0,
                    },
                    "description": "测试茶歇选项",
                }
            },
        }
        res = studio_io.save_module_config("tea_break", payload, project_root=root)
        assert res["count"] == 1
        loaded = studio_io.load_module_config("tea_break", project_root=root)
        assert loaded["confirm_x_ratio"] == pytest.approx(0.86)
        assert "回复生命" in loaded["by_option"]
        assert loaded["by_option"]["回复生命"]["state_rules"]["low_hp_bonus"] == pytest.approx(25.0)
        boot = studio_io.get_bootstrap_data(project_root=root)
        assert boot["counts"]["tea_break"] == 1
