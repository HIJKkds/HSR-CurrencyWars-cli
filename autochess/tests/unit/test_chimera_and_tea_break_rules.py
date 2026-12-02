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


def test_chimera_projector_declared_as_low_priority_fallback():
    """「奇美拉投影仪」声明为低优先兜底项：权重明显低于全部常规奇美拉与打工选项。"""
    cfg = _load_chimera_cfg()
    by_name = cfg["by_name"]
    assert "奇美拉投影仪" in by_name, "必须新增「奇美拉投影仪」选项"
    projector = by_name["奇美拉投影仪"]
    assert projector["weight"] == 12.0
    assert projector["weight"] < cfg["default_weight"]
    assert projector.get("fallback_only") is True
    assert projector.get("notes"), "低优先兜底说明必须写入配置"

    regular_weights = [
        float(entry.get("weight", cfg["default_weight"]))
        for name, entry in by_name.items()
        if name != "奇美拉投影仪" and not str(name).startswith("TODO_")
    ]
    assert projector["weight"] < min(regular_weights), (
        f"投影仪权重必须低于任意常规选项({min(regular_weights)})"
    )
    # 仍高于避雷项分值，保证「全为避雷项」时可兜底
    assert projector["weight"] > 5.0


def test_chimera_projector_recognized_by_alias_and_ocr_variants():
    """主名与「投影仪 / 奇美拉投影」等 OCR 变体都归一到同一 canonical 选项。"""
    cfg = _load_chimera_cfg()
    cards = [
        ({"box": [100, 200, 300, 500]}, "奇美拉投影仪 投影出一个奇美拉"),
        ({"box": [400, 200, 600, 500]}, "咕噜鱼儿 我方小队初始能量提升20"),
    ]
    matched = match_chimera_garden_cards(cards, cfg, "选择奇美拉 奇美拉投影仪 咕噜鱼儿")
    assert [name for _, name in matched] == ["奇美拉投影仪", "咕噜鱼儿"]

    alias_cards = [
        ({"box": [100, 200, 300, 500]}, "投影仪"),
        ({"box": [400, 200, 600, 500]}, "让奇美拉去打工赚金币"),
    ]
    matched_alias = match_chimera_garden_cards(alias_cards, cfg, "奇美拉花园 确认选择")
    assert [name for _, name in matched_alias] == ["奇美拉投影仪", "让奇美拉去打工赚金币"]

    # 普通角色卡（含羁绊/描述文字）绝不因「投影仪」别名被误匹配
    normal_cards = [
        ({"box": [100, 200, 300, 500]}, "万敌 奇兽花园 3"),
        ({"box": [400, 200, 600, 500]}, "风堇 奇兽花园 治疗 4"),
    ]
    assert match_chimera_garden_cards(normal_cards, cfg, "奇兽花园 万敌 风堇") == []


def test_chimera_projector_scored_low_and_never_beats_regular_chimera():
    """投影仪可正常记分，但常规情况下永远不会盖过正常奇美拉。"""
    cfg = _load_chimera_cfg()
    for stage in ("1-2", "2-3", "3-5"):
        p_score = score_chimera_candidate("奇美拉投影仪", cfg, stage_str=stage)
        assert p_score == 12.0
        for name, entry in cfg["by_name"].items():
            if name == "奇美拉投影仪" or str(name).startswith("TODO_"):
                continue
            other = score_chimera_candidate(name, cfg, stage_str=stage)
            if name in ("画饼王",):
                continue  # 1-7 之后的硬避雷项单独验证
            assert other > p_score, f"{stage} 节点 {name} 常规奇美拉必须高于投影仪({other} vs {p_score})"

    # 1-7 之后画饼王转为避雷项(5.0)：此时投影仪优先于避雷项兜底
    keep_aware = score_chimera_candidate("画饼王", cfg, stage_str="2-3")
    assert score_chimera_candidate("奇美拉投影仪", cfg, stage_str="2-3") > keep_aware
    # 严酷恶魔高金禁选(5.0)：投影仪同样优先
    cruel = score_chimera_candidate("严酷恶魔", cfg, stage_str="2-2", hp=80, gold=55)
    assert score_chimera_candidate("奇美拉投影仪", cfg, stage_str="2-2") > cruel


def test_chimera_projector_does_not_win_when_better_chimera_present():
    """弹窗同时出现投影仪与正常奇美拉时，胜出者必须是正常奇美拉。"""
    from core.state_machine.context import PerceptionContext
    from core.state_machine.nodes.modals.base import SpecialModalContext
    from core.state_machine.nodes.modals.chimera_garden import ChimeraGardenHandler
    from core.infra.action import ActionExecutor

    cfg = _load_chimera_cfg()
    cards = [
        {"class_name": "slot_shop", "box": [350, 300, 600, 650], "center": (475, 475), "ocr_text": "奇美拉投影仪"},
        {"class_name": "slot_shop", "box": [700, 300, 950, 650], "center": (825, 475), "ocr_text": "咕噜鱼儿 初始能量提升20"},
    ]
    confirm_btn = {"class_name": "btn_battle", "box": [860, 820, 1060, 890], "center": (960, 855), "ocr_text": "确认选择"}
    ctx = PerceptionContext(
        resolution=(1920, 1080),
        detections=cards + [confirm_btn],
        all_ocr_text="选择奇美拉 奇兽花园 奇美拉投影仪 咕噜鱼儿 确认选择",
    )
    modal_ctx = SpecialModalContext(
        node=None,
        ctx=ctx,
        shop_cards=cards,
        cards_with_ocr=[(c, c["ocr_text"]) for c in cards],
        all_card_text="奇美拉投影仪 咕噜鱼儿",
        full_ocr_text=ctx.all_ocr_text,
        modal_confirm_btn=confirm_btn,
        chimera_cfg=cfg,
    )
    res = ChimeraGardenHandler().execute(modal_ctx, ChimeraGardenHandler().match(modal_ctx) or [], ActionExecutor(dry_run=True))
    assert res.success is True
    assert "咕噜鱼儿" in res.message
    assert "奇美拉投影仪" not in res.message


def test_chimera_projector_fallback_only_cap_blocks_stage_and_prototype_bonus():
    """fallback_only 兜底项统一封顶：即便配置被抬高阶段权重/原型加成，也绝不盖过常规奇美拉。"""
    import copy

    cfg = _load_chimera_cfg()
    boosted = copy.deepcopy(cfg)
    entry = boosted["by_name"]["奇美拉投影仪"]
    entry["stage_weights"] = {"1-": 99.0, "2-": 99.0, "3-": 99.0}
    entry["prototype_role"] = "万敌"
    entry["prototype_on_field_bonus"] = 40.0
    s = score_chimera_candidate("奇美拉投影仪", boosted, stage_str="2-2", field_heroes={"万敌"})
    assert s <= float(boosted.get("fallback_only_score_cap", 15.0))
    assert score_chimera_candidate("咕噜鱼儿", boosted, stage_str="2-2") > s
    # 仍高于纯避雷档(5.0)，保证其余候选全为避雷项时可兜底
    assert s > score_chimera_candidate("画饼王", boosted, stage_str="2-2")


def test_chimera_projector_fallback_chosen_when_all_others_are_avoided():
    """界面仅剩投影仪与避雷项（画饼王 1-7 后）时，投影仪以低分兜底胜出。"""
    from core.infra.action import ActionExecutor
    from core.state_machine.context import PerceptionContext
    from core.state_machine.match_state import GLOBAL_MATCH_STATE
    from core.state_machine.nodes.modals.base import SpecialModalContext
    from core.state_machine.nodes.modals.chimera_garden import ChimeraGardenHandler

    cfg = _load_chimera_cfg()
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test_projector_fallback")
    GLOBAL_MATCH_STATE.stage = "2-3"
    try:
        cards = [
            {"class_name": "slot_shop", "box": [350, 300, 600, 650], "center": (475, 475), "ocr_text": "奇美拉投影仪"},
            {"class_name": "slot_shop", "box": [700, 300, 950, 650], "center": (825, 475), "ocr_text": "画饼王"},
        ]
        confirm_btn = {"class_name": "btn_battle", "box": [860, 820, 1060, 890], "center": (960, 855), "ocr_text": "确认选择"}
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=cards + [confirm_btn],
            all_ocr_text="选择奇美拉 奇兽花园 奇美拉投影仪 画饼王 确认选择",
        )
        modal_ctx = SpecialModalContext(
            node=None,
            ctx=ctx,
            shop_cards=cards,
            cards_with_ocr=[(c, c["ocr_text"]) for c in cards],
            all_card_text="奇美拉投影仪 画饼王",
            full_ocr_text=ctx.all_ocr_text,
            modal_confirm_btn=confirm_btn,
            chimera_cfg=cfg,
        )
        handler = ChimeraGardenHandler()
        matched = handler.match(modal_ctx)
        assert matched is not None
        res = handler.execute(modal_ctx, matched, ActionExecutor(dry_run=True))
        assert res.success is True
        assert "奇美拉投影仪" in res.message
    finally:
        GLOBAL_MATCH_STATE.reset_for_new_match("unit_test")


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
