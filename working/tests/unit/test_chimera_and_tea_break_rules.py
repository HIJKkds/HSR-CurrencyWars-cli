# -*- coding: utf-8 -*-
"""
奇兽花园（奇美拉花园）与幕后茶歇（幕间茶歇）实机数据与声明式规则单元测试。
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.state_machine.nodes.modals.chimera_garden import (
    match_chimera_garden_cards,
    score_chimera_candidate,
)
from core.state_machine.nodes.tea_break_node import (
    load_tea_break_config,
    score_tea_break_option,
)


def _load_chimera_cfg():
    return json.loads((ROOT / "data/chimera_garden_weights.json").read_text(encoding="utf-8"))


def test_chimera_garden_data_has_all_14_chimeras_and_gold_option():
    cfg = _load_chimera_cfg()
    by_name = cfg["by_name"]
    assert not any(k.startswith("TODO_") for k in by_name)
    expected = {
        "咕噜鱼儿", "胶糖卷", "自由之角",
        "蜜果羹", "猫咪神偷", "燕麦粥", "努努斯", "车厘比斯",
        "工作狂", "看乐子", "画饼王", "说怪话", "急先锋", "严酷恶魔",
        "让奇美拉去打工赚金币",
    }
    assert expected.issubset(set(by_name.keys()))
    assert "奇兽花园" in cfg["trigger_keywords"]
    # 验证3星奇美拉除以3后的1星基准描述
    assert "10%" in by_name["蜜果羹"]["effect_1star"]
    assert "10%" in by_name["猫咪神偷"]["effect_1star"]
    assert "10%" in by_name["燕麦粥"]["effect_1star"]
    assert "16%" in by_name["努努斯"]["effect_1star"]
    assert "10%" in by_name["车厘比斯"]["effect_1star"]


def test_chimera_huabingwang_avoided_from_1_7():
    cfg = _load_chimera_cfg()
    s_early = score_chimera_candidate("画饼王", cfg, stage_str="1-5")
    s_cutoff = score_chimera_candidate("画饼王", cfg, stage_str="1-7")
    s_late = score_chimera_candidate("画饼王", cfg, stage_str="2-3")
    s_gold = score_chimera_candidate("让奇美拉去打工赚金币", cfg, stage_str="1-7")
    assert s_early >= 85.0
    assert s_cutoff <= 10.0
    assert s_late <= 10.0
    assert s_gold > s_cutoff


def test_chimera_cruel_devil_swap_hp_gold_rules():
    cfg = _load_chimera_cfg()
    # 金币过多(>=40)且血量健康：严禁选择
    s_rich = score_chimera_candidate("严酷恶魔", cfg, stage_str="2-2", hp=80, gold=55)
    assert s_rich <= 10.0
    # 血量远低于金币：优先救援保命
    s_rescue = score_chimera_candidate("严酷恶魔", cfg, stage_str="2-4", hp=22, gold=58)
    assert s_rescue >= 80.0
    # 开局早期(<=1-3)且低金：可考虑选择
    s_open = score_chimera_candidate("严酷恶魔", cfg, stage_str="1-2", hp=100, gold=12)
    assert s_open >= 75.0


def test_chimera_prototype_role_on_field_bonus():
    cfg = _load_chimera_cfg()
    s_without = score_chimera_candidate("燕麦粥", cfg, stage_str="2-1", field_heroes={"遐蝶"})
    s_with = score_chimera_candidate("燕麦粥", cfg, stage_str="2-1", field_heroes={"阿格莱雅", "遐蝶"})
    assert s_with >= s_without + 20.0


def test_chimera_matches_by_qishou_garden_and_names():
    cfg = _load_chimera_cfg()
    cards = [
        ({"box": [100, 200, 300, 500]}, "咕噜鱼儿 我方小队初始能量提升20"),
        ({"box": [400, 200, 600, 500]}, "让奇美拉去打工赚金币！"),
    ]
    matched = match_chimera_garden_cards(cards, cfg, "奇兽花园 选择奇美拉 咕噜鱼儿")
    assert [name for _, name in matched] == ["咕噜鱼儿", "让奇美拉去打工赚金币"]


def test_tea_break_prefers_any_non_return_option():
    cfg = load_tea_break_config()
    assert not any(k.startswith("TODO_") for k in (cfg.get("by_option") or {}))
    ret_score, _, is_ret, _ = score_tea_break_option("返回", cfg)
    ret_prep_score, _, is_ret_prep, _ = score_tea_break_option("返回备战界面", cfg)
    hack_score, _, is_hack_ret, _ = score_tea_break_option("骇入敌人数据", cfg)
    unknown_score, _, is_unk_ret, _ = score_tea_break_option("全新未知茶歇选项", cfg)
    assert is_ret is True
    assert is_ret_prep is True
    assert is_hack_ret is False
    assert is_unk_ret is False
    assert hack_score > ret_score
    assert unknown_score > ret_score
    assert unknown_score > ret_prep_score
