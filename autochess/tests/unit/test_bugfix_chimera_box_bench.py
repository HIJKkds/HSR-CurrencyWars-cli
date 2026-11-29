# -*- coding: utf-8 -*-
"""
回归测试：2026-11-28 实机自运行暴露的 3 个关键 Bug 修复验证
1. 正常英雄商店出现「奇兽花园」羁绊字样（如万敌/阿格莱雅/风堇卡面或左侧羁绊栏）时，
   ChimeraGardenHandler 与 try_dispatch_known_special_modal 严禁误劫持正常商店；
   真奇美拉花园弹窗（含奇美拉名或「选择奇美拉」/「确认选择」）仍精准匹配。
2. 备战席武装箱（jjwzx.png / jywzx.png）不再被 active_roster_filter 裁剪，
   经 ArcFace OOD 回退 + DeepMetricEngine 识别为「进阶武装箱」/「简易武装箱」而非角色，
   且被 is_clickable_special_item 识别为可点击特殊箱子，备战席满时优先点击开启而不当角色卖或上阵。
3. 备战席乐观买牌（record_shop_buy）后在动画落地前同步感知帧：
   - 保留真实角色名（如「真珠」），不再退化成 0 分「新购角色」；
   - get_eviction_candidate 绝不立刻出售刚买下的乐观占位角色或「新购角色」，彻底消灭「买真珠->卖新购角色」死循环。
"""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.decision.board_ledger import BenchSlotState, BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.mechanics.equipment_catalog import is_clickable_special_item
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.season.manager import get_season_manager
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.modal_guard import try_dispatch_known_special_modal
from core.state_machine.nodes.modals.base import SpecialModalContext
from core.state_machine.nodes.modals.chimera_garden import (
    ChimeraGardenHandler,
    match_chimera_garden_cards,
)


def _load_chimera_cfg():
    return json.loads((ROOT / "data/chimera_garden_weights.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Bug 1: 正常英雄商店含「奇兽花园」羁绊字样绝不被 ChimeraGardenHandler 误劫持
# ---------------------------------------------------------------------------
def test_bug1_regular_hero_shop_with_qishou_garden_bond_not_hijacked():
    cfg = _load_chimera_cfg()
    shop_cards = [
        {
            "class_name": "slot_shop",
            "name": "万敌",
            "similarity": 0.94,
            "is_empty": False,
            "box": [420, 480, 620, 720],
            "center": (520, 600),
            "ocr": {"raw_text": "万敌 奇兽花园 3"},
        },
        {
            "class_name": "slot_shop",
            "name": "风堇",
            "similarity": 0.95,
            "is_empty": False,
            "box": [650, 480, 850, 720],
            "center": (750, 600),
            "ocr": {"raw_text": "风堇 奇兽花园 治疗 4"},
        },
        {
            "class_name": "slot_shop",
            "name": "真珠",
            "similarity": 0.93,
            "is_empty": False,
            "box": [880, 480, 1080, 720],
            "center": (980, 600),
            "ocr": {"raw_text": "真珠 千星商会 3"},
        },
    ]
    dets = shop_cards + [
        {"class_name": "slot_special_shop", "box": [60, 120, 140, 180], "center": (100, 150)},
        {"class_name": "btn_refresh", "box": [1550, 820, 1720, 900], "center": (1635, 860)},
        {"class_name": "btn_buy_exp", "box": [220, 820, 390, 900], "center": (305, 860)},
        {"class_name": "btn_battle", "box": [1680, 650, 1880, 750], "center": (1780, 700), "ocr_text": "出战"},
    ]
    ctx = PerceptionContext(
        resolution=(1920, 1080),
        detections=dets,
        all_ocr_text="奇兽花园 2/4 万敌 奇兽花园 风堇 真珠 刷新 购买经验 出战",
    )

    # 1. ChimeraGardenHandler.match 必须返回 None
    modal_ctx = SpecialModalContext(
        node=None,
        ctx=ctx,
        shop_cards=shop_cards,
        cards_with_ocr=[(c, c["ocr"]["raw_text"]) for c in shop_cards],
        all_card_text="万敌 奇兽花园 风堇 真珠",
        full_ocr_text=ctx.all_ocr_text,
        modal_confirm_btn=None,
        chimera_cfg=cfg,
    )
    assert ChimeraGardenHandler().match(modal_ctx) is None

    # 2. match_chimera_garden_cards 仅有「奇兽花园」羁绊词而无奇美拉名、无确认键时也必须返回空
    assert match_chimera_garden_cards(
        [(c, c["ocr"]["raw_text"]) for c in shop_cards],
        cfg,
        "奇兽花园 万敌 风堇",
        has_confirm_btn=False,
    ) == []

    # 3. 即使左上角存在常驻 slot_special_shop，try_dispatch_known_special_modal 也不得劫持常规角色商店
    class DummyExec:
        def click_box(self, *a, **k):
            raise AssertionError("不应在常规角色商店触发弹窗点击")

    dummy_node = SimpleNamespace(policy_engine=None, board_ledger=None, equipment_mgr=None)
    assert try_dispatch_known_special_modal(dummy_node, ctx, DummyExec()) is None


def test_bug1_real_chimera_garden_modal_still_matches():
    cfg = _load_chimera_cfg()
    cards = [
        {"class_name": "slot_shop", "box": [350, 300, 600, 650], "center": (475, 475), "ocr_text": "咕噜鱼儿 初始能量提升20"},
        {"class_name": "slot_shop", "box": [700, 300, 950, 650], "center": (825, 475), "ocr_text": "让奇美拉去打工赚金币"},
    ]
    confirm_btn = {"class_name": "btn_battle", "box": [860, 820, 1060, 890], "center": (960, 855), "ocr_text": "确认选择"}
    ctx = PerceptionContext(
        resolution=(1920, 1080),
        detections=cards + [confirm_btn],
        all_ocr_text="选择奇美拉 奇兽花园 咕噜鱼儿 让奇美拉去打工赚金币 确认选择",
    )
    modal_ctx = SpecialModalContext(
        node=None,
        ctx=ctx,
        shop_cards=cards,
        cards_with_ocr=[(c, c["ocr_text"]) for c in cards],
        all_card_text="咕噜鱼儿 让奇美拉去打工赚金币",
        full_ocr_text=ctx.all_ocr_text,
        modal_confirm_btn=confirm_btn,
        chimera_cfg=cfg,
    )
    matched = ChimeraGardenHandler().match(modal_ctx)
    assert matched is not None
    assert [name for _, name in matched] == ["咕噜鱼儿", "让奇美拉去打工赚金币"]


# ---------------------------------------------------------------------------
# Bug 2: 武装箱 (jjwzx / jywzx) 不再被误认为角色，完整走实机视觉检索链路
# ---------------------------------------------------------------------------
def test_bug2_armament_boxes_recognized_as_clickable_boxes_not_heroes():
    # 1. 白名单与可点击集合包含 jjwzx / jywzx
    assert is_clickable_special_item("jjwzx") is True
    assert is_clickable_special_item("jywzx") is True
    assert is_clickable_special_item("进阶武装箱") is True
    assert is_clickable_special_item("简易武装箱") is True

    roster = SlotMetricMatcher._build_active_roster_filter()
    assert roster is not None
    assert "jjwzx" in roster
    assert "jywzx" in roster

    # 2. 用真实图鉴原图 jjwzx.png / jywzx.png 贴到 1920x1080 画布上走 SlotMetricMatcher 全链路（ArcFace + DeepMetricEngine）
    gallery_dir = ROOT.parent / "YOLO" / "deep_metric" / "gallery"
    jj_path = gallery_dir / "characters_low" / "jjwzx.png"
    jy_path = gallery_dir / "characters_low" / "jywzx.png"
    if not (jj_path.is_file() and jy_path.is_file()):
        pytest.skip("gallery jjwzx.png / jywzx.png not present")

    jj_img = cv2.imdecode(np.fromfile(str(jj_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    jy_img = cv2.imdecode(np.fromfile(str(jy_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert jj_img is not None and jy_img is not None

    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    h1, w1 = jj_img.shape[:2]
    h2, w2 = jy_img.shape[:2]
    canvas[860 : 860 + h1, 300 : 300 + w1] = jj_img
    canvas[860 : 860 + h2, 500 : 500 + w2] = jy_img

    lock = threading.RLock()
    owner = SimpleNamespace(
        enable_metric=True,
        use_arcface=True,
        gallery_dir=str(gallery_dir),
        device="cpu",
        backbone_type="dinov2",
        cpu_threads=4,
        _lock=lock,
        _get_cache_lock=lambda: lock,
        metric_engine=None,
        arcface_classifier=None,
        ocr_engine=None,
    )
    SlotMetricMatcher.init_metric_engine(owner)
    assert owner.metric_engine is not None

    dets = [
        {"class_name": "slot_bench", "box": [300, 860, 300 + w1, 860 + h1], "center": (300 + w1 // 2, 860 + h1 // 2)},
        {"class_name": "slot_bench", "box": [500, 860, 500 + w2, 860 + h2], "center": (500 + w2 // 2, 860 + h2 // 2)},
    ]
    applied, _ = SlotMetricMatcher.run_metric_stage(
        owner, canvas, dets, True, get_season_manager()
    )
    assert applied is True
    assert dets[0]["is_empty"] is False
    assert dets[1]["is_empty"] is False
    assert dets[0]["name"] == "进阶武装箱", f"jjwzx 被误识别为 {dets[0]}"
    assert dets[1]["name"] == "简易武装箱", f"jywzx 被误识别为 {dets[1]}"

    # 3. 备战席满且含「进阶武装箱」时，商店决策优先点击开启武装箱释放槽位而非卖角色
    pe = CurrencyWarPolicyEngine()
    full_bench = [
        BenchSlotState(slot_id=i + 1, role_name="三月七", is_occupied=True, box=[200 + i * 100, 860, 280 + i * 100, 960], center=(240 + i * 100, 910))
        for i in range(8)
    ] + [
        BenchSlotState(slot_id=9, role_name="进阶武装箱", is_occupied=True, box=[1000, 860, 1080, 960], center=(1040, 910))
    ]
    plan = pe.plan_shop_decision(
        bench_units=full_bench,
        shop_cards=[{"class_name": "slot_shop", "name": "花火", "cost": 3, "center": (500, 500)}],
        field_units=[],
        current_gold=20,
    )
    assert plan["actions"][0]["action_type"] == "click_item"
    assert plan["actions"][0]["character_id"] == "进阶武装箱"


# ---------------------------------------------------------------------------
# Bug 3: 备战席乐观买牌保留真名 & 绝不秒卖刚买下的角色/「新购角色」
# ---------------------------------------------------------------------------
def test_bug3_optimistic_buy_preserves_role_name_and_never_evicted():
    pe = CurrencyWarPolicyEngine()
    ledger = BoardLedger()
    ledger.current_gold = 30
    ledger.bench_slots.extend([
        BenchSlotState(
            slot_id=i + 1,
            role_name="娜塔莎" if i < 8 else "",
            is_occupied=(i < 8),
            box=[200 + i * 100, 860, 280 + i * 100, 960],
            center=(240 + i * 100, 910),
        )
        for i in range(9)
    ])

    # 买下「真珠」，填满第 9 个备战席槽位
    assert ledger.record_shop_buy("真珠", cost=3) is True
    assert ledger.bench_slots[8].role_name == "真珠"
    assert ledger.bench_slots[8].optimistic_buy_until > time.time()

    # 买牌后 0.1s 感知帧同步：第 9 槽视觉仍为 empty（动画未落地），商店处于展开态
    bench_dets = [
        {
            "class_name": "slot_bench",
            "name": "娜塔莎" if i < 8 else "empty",
            "is_empty": (i == 8),
            "box": [200 + i * 100, 860, 280 + i * 100, 960],
            "center": (240 + i * 100, 910),
        }
        for i in range(9)
    ]
    shop_dets = [
        {"class_name": "slot_shop", "name": "黑天鹅", "box": [400 + i * 200, 480, 560 + i * 200, 700], "center": (480 + i * 200, 590)}
        for i in range(3)
    ]
    ctx = PerceptionContext(resolution=(1920, 1080), detections=bench_dets + shop_dets)
    ledger.sync_from_perception(ctx)

    # 1. 第 9 槽必须保留真名「真珠」（而非退化成 0 分「新购角色」）
    assert ledger.bench_slots[8].is_occupied is True
    assert ledger.bench_slots[8].role_name == "真珠"
    assert ledger.bench_slots[8].optimistic_buy_until > time.time()

    # 2. 备战席满时，get_eviction_candidate 绝不能出售刚买下的「真珠」
    evict = pe.get_eviction_candidate(ledger)
    assert evict is not None
    assert evict.role_name == "娜塔莎"
    assert evict.slot_id != 9

    # 3. 即便历史路径残留「新购角色」，get_eviction_candidate 也绝不将其当 0 分卡出售
    placeholder_only = [
        BenchSlotState(slot_id=1, role_name="新购角色", is_occupied=True, center=(240, 910)),
    ]
    assert pe.get_eviction_candidate(placeholder_only) is None
