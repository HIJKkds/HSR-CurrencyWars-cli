# -*- coding: utf-8 -*-
"""tests/unit/test_train_shop_positioning_and_halo_focus.py

三大实战优化回归（严格只读内存态，不触碰真实鼠标键盘/模型）：
A. 主动打开列车商店：slot_special_shop 主动入口 + 开拓力读数闭环 + 防反复开关冷却；
B. 前后排严格站位分层：唯一主 C 必占前排 / 灵活位让纯前排 / 严格全序零振荡；
C. 主角光环绝不授予与本局主要阵容无关的凑数角色（核心阵容守卫）。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Set
from unittest import mock

import numpy as np
import pytest

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.infra.action import ActionExecutor
from core.perception._recognizer.slot_ocr_pipeline import SlotOcrPipeline
from core.season.fuzzy_matcher import ProtagonistHaloMatcher
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.combat_node import CombatStateNode
from core.state_machine.nodes.modals.train_shop import (
    get_min_train_shop_item_price,
    is_train_shop_bond_active,
    mark_train_shop_open_attempt,
    read_trailblaze_power,
    record_train_shop_visit,
    should_proactively_open_train_shop,
)
from core.state_machine.nodes.protagonist_node import ProtagonistSelectStateNode
from tests.support.builders import build_ctx, build_ledger, det, field_slot, shop_card
from tests.support.fakes import FakeExecutor


# ---------------------------------------------------------------------------
# 通用构造器
# ---------------------------------------------------------------------------

def _fresh_engine(main_bond: str = "") -> CurrencyWarPolicyEngine:
    """构造确定性策略引擎：清空账号画像/阵容模型，避免外部数据抖动。"""
    pe = CurrencyWarPolicyEngine()
    pe.account_profile = None
    pe.main_bond = main_bond
    pe.lineup_model_scorer = None
    return pe


def _ledger_with_field(roles: List[Dict[str, Any]], *, round_num: int = 4) -> BoardLedger:
    """按 [(role_name, row, center)] 构造场上台账。"""
    ledger = build_ledger(round_num=round_num, current_pop=len(roles), max_capacity=len(roles))
    ledger.field_slots = []
    for idx, item in enumerate(roles):
        ledger.field_slots.append(
            field_slot(
                slot_id=idx,
                role_name=item["role_name"],
                row=item["row"],
                center=item["center"],
            )
        )
    return ledger


def _dets_from_field(roles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把场上槽位转换成 slot_front 检测框（供状态机判定/羁绊同步使用）。"""
    out: List[Dict[str, Any]] = []
    for item in roles:
        cx, cy = item["center"]
        out.append(
            det(
                "slot_front",
                [cx - 60, cy - 60, cx + 60, cy + 60],
                name=item["role_name"],
                similarity=0.95,
            )
        )
    return out


def _train_shop_hud_det(power_text: str = "开拓力 40") -> Dict[str, Any]:
    """左上角常驻开拓力徽章检测框（真实几何比例）。"""
    return det("slot_special_shop", [40, 110, 190, 175], ocr_text=power_text)


def _train_bond_ledger(round_num: int = 3) -> BoardLedger:
    """已激活开拓银轨（瓦尔特 + 三月七 = 2 名成员）的整备台账。"""
    ledger = _ledger_with_field(
        [
            {"role_name": "瓦尔特", "row": "前排", "center": (420, 460)},
            {"role_name": "三月七", "row": "前排", "center": (640, 460)},
        ],
        round_num=round_num,
    )
    ledger.max_capacity = 6
    return ledger


# ===========================================================================
# 模块 A：主动打开列车商店
# ===========================================================================

def test_a01_min_train_shop_item_price_reads_lowest_positive_price() -> None:
    """最低定价：跳过 price<=0 的免费/占位条目，缺省回退 15。"""
    cfg = {
        "train_shop": {
            "by_title": {
                "免费占位": {"price": 0, "weight": 120.0},
                "低价商品": {"price": 15, "weight": 100.0},
                "高价商品": {"price": 75, "weight": 100.0},
            }
        }
    }
    assert get_min_train_shop_item_price(cfg) == 15
    assert get_min_train_shop_item_price({"train_shop": {"by_title": {"仅免费": {"price": 0}}}}) == 15
    assert get_min_train_shop_item_price({"train_shop": {"by_title": {}}}) == 15
    # 真实 SSOT 数据：列车商店最低正价为 15
    assert get_min_train_shop_item_price() == 15


def test_a02_ocr_light_det_skip_reads_prep_hud_trailblaze_power() -> None:
    """备战画面左上角小徽章也必须用轻量 Det-skip 稳定读出开拓力（不再被跳过）。"""
    class _StubOcr:
        def __init__(self, text: str) -> None:
            self.text = text
            self.roi_calls: List[Any] = []

        def recognize_roi(self, frame: Any, box: Any = None, **kwargs: Any):
            self.roi_calls.append((list(box or []), bool(kwargs.get("skip_detection", False))))
            return self.text, 0.93

        def recognize_rois_bypass_batch(self, frame: Any, boxes: Any, **kwargs: Any):
            return [("", 0.0) for _ in boxes]

    class _Owner:
        def __init__(self, ocr: Any) -> None:
            self.ocr_engine = ocr
            self._lock = threading.RLock()

        def _get_cache_lock(self):
            return self._lock

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tiny_hud_box = [40, 110, 58, 126]  # 18x16 的极小 HUD 徽章：仍必须读数值
    ocr = _StubOcr("开拓力 45")
    owner = _Owner(ocr)
    dets = [
        det("slot_special_shop", tiny_hud_box),
        det("slot_front", [380, 420, 500, 540], name="瓦尔特", similarity=0.95),
    ]
    _, extra = SlotOcrPipeline.run_ocr_stage(owner, frame, dets)
    assert extra.get("trailblaze_power") == 45
    assert ocr.roi_calls, "HUD 徽章必须执行 OCR"
    assert ocr.roi_calls[0][1] is True, "HUD 徽章应走轻量 Det-skip（复用缓存）"


def test_a03_ocr_skips_extreme_tiny_noise_box_outside_hud() -> None:
    """画面其它位置的极端微小噪声误检框（<24px）仍应跳过 OCR，不产生开拓力读数。"""
    class _StubOcr:
        def __init__(self) -> None:
            self.roi_calls: List[Any] = []

        def recognize_roi(self, frame: Any, box: Any = None, **kwargs: Any):
            self.roi_calls.append(list(box or []))
            return "开拓力 99", 0.9

    class _Owner:
        def __init__(self, ocr: Any) -> None:
            self.ocr_engine = ocr
            self._lock = threading.RLock()

        def _get_cache_lock(self):
            return self._lock

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ocr = _StubOcr()
    dets = [
        det("slot_special_shop", [900, 700, 912, 708]),  # 12x8 噪声框，位于画面右下方
        det("slot_front", [380, 420, 500, 540], name="瓦尔特", similarity=0.95),
    ]
    _, extra = SlotOcrPipeline.run_ocr_stage(_Owner(ocr), frame, dets)
    assert extra.get("trailblaze_power") is None
    assert ocr.roi_calls == []


def test_a04_proactive_open_when_bond_active_and_power_enough() -> None:
    """羁绊激活 + 开拓力 >= 最低定价 -> 主动点击左上角徽章开店。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test")
    pe = _fresh_engine()
    ledger = _train_bond_ledger(round_num=3)
    ctx = build_ctx([_train_shop_hud_det("开拓力 40")] + _dets_from_field(
        [{"role_name": "瓦尔特", "row": "前排", "center": (420, 460)},
         {"role_name": "三月七", "row": "前排", "center": (640, 460)}]
    ))
    assert is_train_shop_bond_active(ctx=ctx, board_ledger=ledger, policy_engine=pe)

    ok, target, reason = should_proactively_open_train_shop(ctx, ledger, pe)
    assert ok is True
    assert isinstance(target, dict) and target.get("class_name") == "slot_special_shop"
    assert "开拓力" in reason and "40" in reason

    # 点击后记录尝试水位：同一回合内不再重复点击（防抖冷却）
    mark_train_shop_open_attempt(ledger, 3, 40)
    ok2, target2, _ = should_proactively_open_train_shop(ctx, ledger, pe)
    assert ok2 is False and target2 is None

    # 买完退出后记录访问水位：本回合开拓力未增长 -> 绝不重开
    record_train_shop_visit(ledger, 3, 40)
    ok3, _, reason3 = should_proactively_open_train_shop(ctx, ledger, pe)
    assert ok3 is False
    assert "已逛过" in reason3


def test_a05_proactive_open_reopens_only_after_power_growth_and_cooldown() -> None:
    """本回合已逛过，但开拓力增长且冷却已过 -> 允许再次开店补充购买。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test")
    pe = _fresh_engine()
    ledger = _train_bond_ledger(round_num=3)
    dets = _dets_from_field(
        [{"role_name": "瓦尔特", "row": "前排", "center": (420, 460)},
         {"role_name": "三月七", "row": "前排", "center": (640, 460)}]
    )
    ctx_low = build_ctx([_train_shop_hud_det("开拓力 20")] + dets)
    record_train_shop_visit(ledger, 3, 20)
    ledger.last_train_shop_open_ts = 0.0
    ok_grow, _, _ = should_proactively_open_train_shop(ctx_low, ledger, pe)
    assert ok_grow is False, "开拓力未增长时同回合内不得重开"

    ctx_high = build_ctx([_train_shop_hud_det("开拓力 60")] + dets)
    ledger.last_train_shop_open_ts = time.monotonic()  # 刚点击过，处于 4s 冷却窗口内
    ok_no_cd, _, _ = should_proactively_open_train_shop(ctx_high, ledger, pe)
    assert ok_no_cd is False, "冷却未过时不得重开"

    ledger.last_train_shop_open_ts = -1.0e6
    ok_reopen, target, reason = should_proactively_open_train_shop(ctx_high, ledger, pe)
    assert ok_reopen is True and isinstance(target, dict)
    assert "增长" in reason


def test_a06_proactive_open_gates_on_bond_shop_modal_and_power() -> None:
    """三重门控：羁绊未激活 / 已有 slot_shop / 有 btn_confirm / 开拓力不足 一律不主动开店。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test")
    pe = _fresh_engine()
    ledger = _train_bond_ledger(round_num=3)
    base_dets = _dets_from_field(
        [{"role_name": "瓦尔特", "row": "前排", "center": (420, 460)},
         {"role_name": "三月七", "row": "前排", "center": (640, 460)}]
    )

    # 1) 仅有徽章、场上无列车羁绊成员 -> 羁绊未激活，不开店
    ledger_empty = _ledger_with_field(
        [{"role_name": "黄泉", "row": "前排", "center": (420, 460)}], round_num=3
    )
    ctx_no_bond = build_ctx([
        _train_shop_hud_det("开拓力 40"),
        det("slot_front", [360, 400, 480, 520], name="黄泉", similarity=0.95),
    ])
    ok1, _, reason1 = should_proactively_open_train_shop(ctx_no_bond, ledger_empty, pe)
    assert ok1 is False
    assert "羁绊" in reason1

    # 2) 已展开 slot_shop 商店/弹窗 -> 不开店
    ctx_shop = build_ctx([_train_shop_hud_det("开拓力 40"), shop_card([300, 500, 500, 700], name="黄泉")] + base_dets)
    ok2, _, reason2 = should_proactively_open_train_shop(ctx_shop, ledger, pe)
    assert ok2 is False
    assert "slot_shop" in reason2

    # 3) 存在 btn_confirm 确认态 -> 不开店
    ctx_confirm = build_ctx(
        [_train_shop_hud_det("开拓力 40"), det("btn_confirm", [800, 900, 960, 980], ocr_text="确认")] + base_dets
    )
    ok3, _, reason3 = should_proactively_open_train_shop(ctx_confirm, ledger, pe)
    assert ok3 is False
    assert "btn_confirm" in reason3

    # 4) 开拓力低于最低定价 -> 不开店
    ctx_poor = build_ctx([_train_shop_hud_det("开拓力 5")] + base_dets)
    ok4, _, reason4 = should_proactively_open_train_shop(ctx_poor, ledger, pe)
    assert ok4 is False
    assert "最低定价" in reason4


def test_a07_proactive_probe_once_per_round_when_power_unreadable() -> None:
    """图标暂未读出数字（power=None）：每回合最多主动探查打开 1 次。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test")
    pe = _fresh_engine()
    ledger = _train_bond_ledger(round_num=2)
    dets = [
        det("slot_special_shop", [40, 110, 190, 175], ocr_text=""),
    ] + _dets_from_field(
        [{"role_name": "瓦尔特", "row": "前排", "center": (420, 460)},
         {"role_name": "三月七", "row": "前排", "center": (640, 460)}]
    )
    ctx = build_ctx(dets)
    assert read_trailblaze_power(ctx, fallback_global=True) is None

    ok, target, _ = should_proactively_open_train_shop(ctx, ledger, pe)
    assert ok is True and isinstance(target, dict)
    mark_train_shop_open_attempt(ledger, 2)
    ok2, _, reason2 = should_proactively_open_train_shop(ctx, ledger, pe)
    assert ok2 is False
    assert "探查" in reason2


def test_a08_combat_node_executes_open_train_shop_action() -> None:
    """CombatStateNode 处理 open_train_shop：点击徽章 + 记录尝试水位 + 出战前必须复核。"""
    pe = _fresh_engine()
    ledger = _train_bond_ledger(round_num=5)
    node = CombatStateNode(policy_engine=pe, board_ledger=ledger)
    target = _train_shop_hud_det("开拓力 40")
    ctx = build_ctx([target])
    exe = FakeExecutor()
    with mock.patch.object(
        pe,
        "evaluate_combat_action_bidding",
        return_value={
            "action_type": "open_train_shop",
            "target": target,
            "reason": "开拓力(40)≥最低定价(15)，主动打开列车商店",
        },
    ):
        res = node.step(ctx, exe)
    assert res.success is True
    assert res.action_type == "train_shop_opened"
    assert ledger.needs_recheck_before_battle is True
    assert int(getattr(ledger, "last_train_shop_open_round", -1)) == 5
    assert exe.clicks or exe.box_clicks, "必须真实点击开拓力徽章"


def test_a09_bidding_ladder_bids_open_train_shop_during_prep() -> None:
    """竞价阶梯注册 Tier 5.9 open_train_shop，整备期在出战前必然主动点开一次。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test")
    pe = _fresh_engine()
    ledger = _train_bond_ledger(round_num=3)
    dets = [_train_shop_hud_det("开拓力 40")] + _dets_from_field(
        [{"role_name": "瓦尔特", "row": "前排", "center": (420, 460)},
         {"role_name": "三月七", "row": "前排", "center": (640, 460)}]
    )
    dets.append(det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    ctx = build_ctx(dets)
    bid = CombatBidRules.evaluate_combat_action_bidding(pe, ledger, ctx)
    assert bid.get("action_type") == "open_train_shop"
    assert bid.get("tier") == pytest.approx(5.9, abs=1e-6)
    assert isinstance(bid.get("target"), dict)


# ===========================================================================
# 模块 B：前后排严格站位分层
# ===========================================================================

def _bid(engine: CurrencyWarPolicyEngine, ledger: BoardLedger) -> Dict[str, Any]:
    return CombatBidRules.evaluate_combat_action_bidding(engine, ledger, None)


def test_b01_primary_carry_must_take_front_row_over_pure_front_support() -> None:
    """唯一主 C（前后排）必须挤掉纯前排非主 C 占住前排，绝不让位。"""
    pe = _fresh_engine()
    ledger = _ledger_with_field(
        [{"role_name": "昔涟", "row": "前排", "center": (400, 400)},
         {"role_name": "遐蝶", "row": "后排", "center": (400, 600)}]
    )
    bid = _bid(pe, ledger)
    assert bid.get("action_type") == "unit_row_swap"
    assert bid.get("role_name") == "遐蝶"
    assert bid.get("target_role") == "昔涟"
    assert bid.get("from_pos") == (400, 600) and bid.get("to_pos") == (400, 400)

    # 换位后站位已最优：绝不反向震荡
    ledger.field_slots = []
    ledger.field_slots = [
        field_slot(0, "遐蝶", row="前排", center=(400, 400)),
        field_slot(1, "昔涟", row="后排", center=(400, 600)),
    ]
    bid2 = _bid(pe, ledger)
    assert bid2.get("action_type") != "unit_row_swap"


def test_b02_flexible_row_yields_front_to_pure_front_role() -> None:
    """同为非主 C 时，纯前排（Tier 2）严格压过灵活前后排（Tier 1），前排无条件对调让位。"""
    pe = _fresh_engine()
    ledger = _ledger_with_field(
        [{"role_name": "千冶·刃", "row": "前排", "center": (400, 400)},
         {"role_name": "昔涟", "row": "后排", "center": (400, 600)}]
    )
    bid = _bid(pe, ledger)
    assert bid.get("action_type") == "unit_row_swap"
    assert bid.get("role_name") == "昔涟"
    assert bid.get("target_role") == "千冶·刃"

    ledger.field_slots = []
    ledger.field_slots = [
        field_slot(0, "昔涟", row="前排", center=(400, 400)),
        field_slot(1, "千冶·刃", row="后排", center=(400, 600)),
    ]
    assert _bid(pe, ledger).get("action_type") != "unit_row_swap"


def test_b03_main_bond_pure_front_beats_non_main_bond_pure_front() -> None:
    """同为纯前排：主羁绊角色（第二关键字）严格优先占前排。"""
    pe = _fresh_engine(main_bond="黄金大饭店")
    pe.derive_main_bond = lambda *_a, **_kw: pe.main_bond  # type: ignore[method-assign]
    ledger = _ledger_with_field(
        [{"role_name": "花火", "row": "前排", "center": (400, 400)},
         {"role_name": "昔涟", "row": "后排", "center": (400, 600)}]
    )
    bid = _bid(pe, ledger)
    assert bid.get("action_type") == "unit_row_swap"
    assert bid.get("role_name") == "昔涟"
    assert bid.get("target_role") == "花火"


def test_b04_locked_primary_carry_from_engine_promotes_to_tier3() -> None:
    """引擎锁定主 C（get_locked_primary_carry）即使角色分类非主 C 也升格 Tier 3。"""
    pe = _fresh_engine()
    pe.get_locked_primary_carry = lambda: "千冶·刃"  # type: ignore[method-assign]
    ledger = _ledger_with_field(
        [{"role_name": "昔涟", "row": "前排", "center": (400, 400)},
         {"role_name": "千冶·刃", "row": "后排", "center": (400, 600)}]
    )
    bid = _bid(pe, ledger)
    assert bid.get("action_type") == "unit_row_swap"
    assert bid.get("role_name") == "千冶·刃"
    assert bid.get("target_role") == "昔涟"


def test_b05_standing_layers_total_order_zero_oscillation() -> None:
    """四层站位全序在连续多帧内收敛：绝无 A<->B 反向换位死循环。"""
    pe = _fresh_engine()
    field = [
        {"role_name": "昔涟", "row": "前排", "center": (400, 400)},
        {"role_name": "千冶·刃", "row": "前排", "center": (600, 400)},
        {"role_name": "遐蝶", "row": "后排", "center": (400, 600)},
        {"role_name": "灵砂", "row": "后排", "center": (600, 600)},
    ]
    ledger = _ledger_with_field(field)
    swap_history: List[Any] = []
    for step in range(12):
        bid = _bid(pe, ledger)
        if bid.get("action_type") not in ("unit_row_swap", "unit_row_adjust"):
            break
        pair = (tuple(bid.get("from_pos") or ()), tuple(bid.get("to_pos") or ()))
        assert (pair[1], pair[0]) not in swap_history, f"第{step}步出现反向换位震荡: {swap_history}"
        swap_history.append(pair)
        src = next(s for s in ledger.field_slots if tuple(s.center) == pair[0])
        dst = next(s for s in ledger.field_slots if tuple(s.center) == pair[1])
        # 换位只交换两个站位上的角色（row 属于站位本身，绝不跟随角色漂移）
        src.role_name, dst.role_name = dst.role_name, src.role_name
        pe._drag_attempt_counts.clear()
    assert len(swap_history) <= 4, f"换位次数异常过多: {swap_history}"
    # 收敛后的不变量：主 C 在前排
    front_roles = [s.role_name for s in ledger.field_slots if s.row == "前排"]
    assert "遐蝶" in front_roles


# ===========================================================================
# 模块 C：主角光环核心阵容守卫
# ===========================================================================

_HALO_DB: Dict[str, Any] = {
    "default_satisfactory_weight": 80.0,
    "by_title": {
        "凑数专属光环": {"tier": "T2", "weight": 70.0, "suitable_roles": ["星期日"]},
        "核心专属光环": {"tier": "T1", "weight": 70.0, "suitable_roles": ["阿格莱雅"]},
        "泛用超级光环": {"tier": "T0", "weight": 95.0, "suitable_roles": []},
        "低分废光环": {"tier": "T3", "weight": 30.0, "suitable_roles": []},
    },
}


def _halo_node(tmp_path: Path, pe: CurrencyWarPolicyEngine) -> ProtagonistSelectStateNode:
    db_path = tmp_path / "halos.json"
    db_path.write_text(json.dumps(_HALO_DB, ensure_ascii=False), encoding="utf-8")
    matcher = ProtagonistHaloMatcher(db_path=db_path)
    return ProtagonistSelectStateNode(policy_engine=pe, halo_matcher=matcher)


def _halo_field_unit(role_name: str, center: Any, *, is_protag: bool = False) -> Dict[str, Any]:
    return {
        "det": det("slot_front", [center[0] - 50, center[1] - 50, center[0] + 50, center[1] + 50], name=role_name),
        "role_name": role_name,
        "score": 100.0,
        "center": center,
        "is_protagonist_slot": is_protag,
    }


def test_c01_filler_role_hit_is_not_satisfactory_and_gets_penalty(tmp_path: Path) -> None:
    """光环只命中场上无关凑数角色：不触发满意止刷，且权重被明显降权。"""
    pe = _fresh_engine()
    node = _halo_node(tmp_path, pe)
    ctx = build_ctx([
        det("slot_shop", [300, 260, 620, 560], ocr={"raw_text": "凑数专属光环"}),
    ])
    card = ctx.detections[0]
    field_units = [_halo_field_unit("星期日", (600, 700))]
    core_roles: Set[str] = {"阿格莱雅"}

    guarded = node._evaluate_halo_card(
        card,
        ctx,
        {"星期日"},
        core_roles,
        field_units=field_units,
        main_carry_role="",
        core_lineup_roles=core_roles,
    )
    assert guarded["matched_field_roles"] == []
    assert guarded["matched_filler_roles"] == ["星期日"]
    assert guarded["filler_only_penalty"] == pytest.approx(-30.0)
    assert guarded["satisfactory"] is False, "仅命中凑数角色绝不可停止刷新"

    unguarded = node._evaluate_halo_card(card, ctx, {"星期日"}, core_roles, field_units=field_units)
    assert unguarded["matched_field_roles"] == ["星期日"]
    assert unguarded["satisfactory"] is True
    assert guarded["effective_weight"] < unguarded["effective_weight"] - 20.0


def test_c02_core_halo_hit_is_satisfactory(tmp_path: Path) -> None:
    """光环命中场上核心阵容角色时仍正常判定满意并优先授予该角色。"""
    pe = _fresh_engine()
    node = _halo_node(tmp_path, pe)
    ctx = build_ctx([
        det("slot_shop", [300, 260, 620, 560], ocr={"raw_text": "核心专属光环"}),
    ])
    card = ctx.detections[0]
    core_roles: Set[str] = {"阿格莱雅"}
    field_units = [_halo_field_unit("阿格莱雅", (600, 700))]
    ev = node._evaluate_halo_card(
        card,
        ctx,
        {"阿格莱雅"},
        core_roles,
        field_units=field_units,
        core_lineup_roles=core_roles,
    )
    assert ev["matched_field_roles"] == ["阿格莱雅"]
    assert ev["matched_filler_roles"] == []
    assert ev["filler_only_penalty"] == pytest.approx(0.0)
    assert ev["satisfactory"] is True


def test_c03_halo_grant_restricted_to_core_lineup_units(tmp_path: Path) -> None:
    """通用高权重光环：授予人选严格限定在核心阵容候选内（绝不浪费给灵砂等凑数角色）。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test")
    pe = _fresh_engine(main_bond="奇兽花园")
    node = _halo_node(tmp_path, pe)
    exe = ActionExecutor(dry_run=True)
    dets = [
        det("slot_shop", [300, 260, 620, 560], ocr={"raw_text": "泛用超级光环"}),
        det("slot_shop", [900, 260, 1220, 560], ocr={"raw_text": "低分废光环"}),
        det("btn_refresh", [420, 580, 500, 630]),
        det("btn_refresh", [1020, 580, 1100, 630]),
        det("slot_front", [720, 110, 820, 210], name="灵砂", similarity=0.95),
        det("slot_front", [600, 680, 700, 780], name="阿格莱雅", similarity=0.95),
        det("num_gold", [1400, 820, 1520, 900], ocr_text="60"),
        det("btn_battle", [1550, 820, 1750, 900], ocr_text="确认"),
    ]
    ctx = build_ctx(dets)
    core_roles = node._get_core_lineup_roles()
    assert "阿格莱雅" in core_roles, f"主羁绊成员必须进入核心阵容: {core_roles}"

    res = node.step(ctx, exe)
    assert res.action_type == "protagonist_role_placed"
    assert "阿格莱雅" in res.message
    assert "灵砂" not in res.message, "绝不可把光环授予无关凑数角色"

    # 对照组：放开核心阵容限制后仍由「确定性 Top-1」守卫兜底（主c/前排 阿格莱雅 压过后台生存位 灵砂），
    # 旧「取第 2 名」逻辑已删除，故不再回落到 灵砂
    node2 = _halo_node(tmp_path, pe)
    with mock.patch.object(node2, "_get_core_lineup_roles", return_value=set()):
        res_free = node2.step(ctx, exe)
    assert "阿格莱雅" in res_free.message
    assert "灵砂" not in res_free.message, "确定性 Top-1 也不得把前台光环让给后台纯生存位"


def test_c04_halo_skips_when_no_core_unit_on_board(tmp_path: Path) -> None:
    """极端开局：场上 0 名核心阵容角色时宁可跳过授予，绝不把光环浪费给凑数挂件。"""
    GLOBAL_MATCH_STATE.reset_for_new_match("unit_test")
    pe = _fresh_engine(main_bond="奇兽花园")
    node = _halo_node(tmp_path, pe)
    exe = ActionExecutor(dry_run=True)
    dets = [
        det("slot_shop", [300, 260, 620, 560], ocr={"raw_text": "泛用超级光环"}),
        det("slot_shop", [900, 260, 1220, 560], ocr={"raw_text": "低分废光环"}),
        det("btn_refresh", [420, 580, 500, 630]),
        det("btn_refresh", [1020, 580, 1100, 630]),
        det("slot_front", [720, 110, 820, 210], name="灵砂", similarity=0.95),
        det("num_gold", [1400, 820, 1520, 900], ocr_text="60"),
        det("btn_battle", [1550, 820, 1750, 900], ocr_text="确认"),
    ]
    ctx = build_ctx(dets)
    res = node.step(ctx, exe)
    assert res.success is False
    assert res.action_type == "protagonist_skip_no_core"


def test_c05_core_lineup_roles_prefers_engine_apis(tmp_path: Path) -> None:
    """鸭子类型协同：引擎侧 get_core_lineup_roles / get_locked_primary_carry 优先生效。"""
    pe = _fresh_engine()
    node = _halo_node(tmp_path, pe)
    assert node._get_core_lineup_roles() == set(), "无任何阵容依据时不得过度限制"

    pe.get_core_lineup_roles = lambda: ["阿格莱雅"]  # type: ignore[method-assign]
    assert node._get_core_lineup_roles() == {"阿格莱雅"}

    pe.get_locked_primary_carry = lambda: "遐蝶"  # type: ignore[method-assign]
    assert node._get_core_lineup_roles() == {"阿格莱雅", "遐蝶"}

    # active_guide_summary 锁定主 C + 阶段角色同样并入
    pe2 = _fresh_engine()
    node2 = _halo_node(tmp_path, pe2)
    pe2.active_guide_summary = {
        "locked_primary_carry": "遐蝶",
        "stage_roles": ["阿格莱雅"],
        "final_roles": ["风堇"],
    }
    pe2.wishlist_roles = ["灵砂"]
    assert node2._get_core_lineup_roles() == {"遐蝶", "阿格莱雅", "风堇", "灵砂"}

