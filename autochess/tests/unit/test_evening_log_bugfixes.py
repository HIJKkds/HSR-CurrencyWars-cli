# -*- coding: utf-8 -*-
"""晚间实测 6 个 Bug 的底层修复回归测试（Batch 2）。

覆盖：
1. 拆装扳手 <-> 穿装 死循环：神装定向转移预留（禁止穿回 source_role，优先目标主 C，TTL 过期）
2. ProgressWatchdog 动作名统一映射 + 商店/结算节点真正消费熔断抑制
3. 商店优先级 A3 统一遵守 buy_score_threshold
4. 满备战席同角色（中文名/拼音别名）重复卖牌防抖 + 台账标准名归一
5. 策略/环境确认后淡出冷却，拦截免费刷新
6. 自动战斗期 UNKNOWN 不落盘 + bad_cases 滚动上限 + 菜品可穿戴 + 穿戴写后记忆
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from core.decision.board_ledger import (
    BenchSlotState,
    BoardLedger,
    FieldSlotState,
    ItemSlotState,
)
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.equipment_reforge_engine import ReforgeActionType
from core.decision.mechanics.equip_transfer_reservation import (
    DEFAULT_TTL_ROUNDS,
    reset_default_equip_transfer_ledger,
)
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.state_machine._runner import guards as guards_mod
from core.state_machine._runner.guards import RunnerGuardMonitor, prune_bad_case_captures
from core.state_machine._runner.progress_watchdog import (
    actions_equivalent,
    extract_suppressed_actions,
    filter_suppressed_action_names,
    is_action_suppressed,
)
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.env_select_node import EnvSelectStateNode
from core.state_machine.nodes.settlement_node import SettlementStateNode
from core.state_machine.nodes.shop_node import DecisionMakeNode
from core.state_machine.nodes.strategy_select_node import StrategySelectStateNode
from core.state_machine.nodes.three_card_selector import _reset_three_card_refresh_state


@pytest.fixture(autouse=True)
def _isolate_transfer_ledger():
    reset_default_equip_transfer_ledger()
    yield
    reset_default_equip_transfer_ledger()


def _engine() -> CurrencyWarPolicyEngine:
    pe = CurrencyWarPolicyEngine()
    pe.lineup_model_scorer = None
    pe.account_profile = None
    return pe


def _det(class_name, box, **kwargs):
    item = {
        "class_name": class_name,
        "box": list(box),
        "center": ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2),
    }
    item.update(kwargs)
    return item


def _empty_bench(count=8):
    return [
        BenchSlotState(slot_id=i + 1, center=(200 + i * 90, 830), is_occupied=False)
        for i in range(count)
    ]


class _FakeExecutor:
    dry_run = True

    def __init__(self):
        self.clicks = []

    def click_box(self, box, **kwargs):
        self.clicks.append(list(box))
        return True

    def click(self, x, y, **kwargs):
        self.clicks.append([x, y])
        return True

    def press_esc(self):
        self.clicks.append("esc")

    def press_key(self, key):
        self.clicks.append(["key", key])


# ---------------------------------------------------------------------------
# 1. 拆装扳手 <-> 穿装 死循环
# ---------------------------------------------------------------------------
def test_wrench_detach_reservation_blocks_reequip_loop():
    pe = _engine()
    reforge = pe.reforge_engine
    bag = [
        {"slot_id": 0, "item_name": "拆装扳手"},
        {"slot_id": 1, "item_name": "生命之花"},
        {"slot_id": 2, "item_name": "光能电池"},
    ]
    field = [
        {"slot_id": 0, "role_name": "昔涟", "star": 2, "equipped_items": ["绝对热量", "火力风暴潮"]},
        {"slot_id": 1, "role_name": "星期日", "star": 1, "equipped_items": ["武器大师"]},
    ]
    dec = reforge.plan_reforge_and_detachment(bag, field, "昔涟", ["武器大师"], round_num=5)
    assert dec.action_type is ReforgeActionType.USE_WRENCH_DETACH
    assert dec.detached_item_name == "武器大师"
    assert dec.target_carry_name == "昔涟"

    reservations = pe.equip_transfer_ledger
    assert reservations.is_source_excluded("武器大师", "星期日", round_num=5)
    assert reservations.is_target("武器大师", "昔涟", round_num=5)

    # 预留存在期间，同一神装绝不重复剥离（防止白费第二把扳手）
    again = reforge.plan_reforge_and_detachment(bag, field, "昔涟", ["武器大师"], round_num=5)
    assert again.action_type is not ReforgeActionType.USE_WRENCH_DETACH

    # 装备引擎消费预留：禁止把武器大师重新穿回星期日，优先给目标主 C 昔涟
    em = EquipmentManager(policy_engine=pe)
    board = BoardLedger(policy_engine=pe, equipment_mgr=em)
    board.round_num = 5
    board.current_gold = 20
    board.field_slots.append(
        FieldSlotState(slot_id=0, role_name="昔涟", is_occupied=True, center=(400, 400), row="前排")
    )
    board.field_slots.append(
        FieldSlotState(slot_id=1, role_name="星期日", is_occupied=True, center=(600, 400), row="后排")
    )
    board.unassigned_items = [ItemSlotState(slot_id=0, item_name="武器大师", center=(1600, 300))]
    actions = em.plan_equipment_actions(board, policy_engine=pe)
    assert actions, "预留存在时应产出把神装交给主 C 的装备动作"
    assert actions[0]["item_name"] == "武器大师"
    assert actions[0]["target_role"] == "昔涟"

    # TTL：回合推进超过 ttl_rounds 后预留自动过期，允许重新评估
    assert not reservations.is_source_excluded(
        "武器大师", "星期日", round_num=5 + DEFAULT_TTL_ROUNDS + 1
    )


# ---------------------------------------------------------------------------
# 2. 看门狗动作名映射 + 节点消费
# ---------------------------------------------------------------------------
def test_watchdog_action_alias_mapping_is_bidirectional():
    assert actions_equivalent("refresh_shop", "shop_refreshed")
    assert actions_equivalent("shop_refreshed", "refresh_shop")
    assert actions_equivalent("buy", "shop_buy")
    assert actions_equivalent("settlement_confirm", "settlement_confirmed")
    assert not actions_equivalent("refresh_shop", "settlement_confirmed")

    assert is_action_suppressed({"shop_refreshed"}, "refresh_shop")
    assert is_action_suppressed({"refresh_shop"}, "shop_refreshed")
    assert not is_action_suppressed(set(), "refresh_shop")

    allowed, skipped = filter_suppressed_action_names(
        ["refresh_shop", "buy_exp", "shop_close"], {"buy_exp"}
    )
    assert allowed == ["refresh_shop", "shop_close"]
    assert skipped == ["buy_exp"]

    ctx = PerceptionContext()
    ctx.extra_info["suppressed_actions"] = ["shop_refreshed"]
    assert extract_suppressed_actions(ctx) == {"shop_refreshed"}
    del ctx.extra_info["suppressed_actions"]
    ctx.extra_info["progress_watchdog"] = {"suppressed_actions": ["shop_buy"]}
    assert extract_suppressed_actions(ctx) == {"shop_buy"}


def _shop_ctx(suppressed):
    ctx = PerceptionContext(
        resolution=(1920, 1080),
        detections=[
            _det("slot_shop", [250, 650, 350, 750], name="花火"),
            _det("slot_shop", [450, 650, 550, 750], name="云璃"),
            _det("btn_refresh", [250, 800, 350, 900]),
            _det("btn_buy_exp", [100, 800, 200, 900]),
            _det("num_gold", [1400, 820, 1520, 900]),
        ],
    )
    if suppressed is not None:
        ctx.extra_info["suppressed_actions"] = list(suppressed)
    return ctx


def _shop_node(pe):
    board = BoardLedger(policy_engine=pe)
    board.current_gold = 20
    board.current_pop = 3
    board.max_capacity = 8
    board.round_num = 2
    return DecisionMakeNode(policy_engine=pe, board_ledger=board)


def test_shop_node_skips_suppressed_refresh_and_closes_shop_gracefully():
    pe = _engine()
    node = _shop_node(pe)
    forced = {
        "actions": [{"action_type": "refresh_shop", "reroll_cost": 2, "reason": "刷新"}],
        "buy_indices": [],
    }
    ctx = _shop_ctx(["shop_refreshed"])
    exe = _FakeExecutor()
    with mock.patch.object(pe, "plan_shop_decision", return_value=forced):
        res = node.step(ctx, exe)
    assert res.action_type == "shop_close"
    assert [250, 800, 350, 900] not in exe.clicks, "被熔断的刷新按钮绝不能被点击"
    assert [1400, 820, 1520, 900] in exe.clicks, "无剩余可执行动作时应优雅收起商店"


def test_shop_node_falls_through_to_allowed_action_when_refresh_suppressed():
    pe = _engine()
    node = _shop_node(pe)
    forced = {
        "actions": [
            {"action_type": "refresh_shop", "reroll_cost": 2, "reason": "刷新"},
            {"action_type": "buy_exp", "reason": "升人口"},
        ],
        "buy_indices": [],
    }
    ctx = _shop_ctx(["shop_refreshed"])
    exe = _FakeExecutor()
    with mock.patch.object(pe, "plan_shop_decision", return_value=forced):
        res = node.step(ctx, exe)
    assert res.action_type == "buy_exp"
    assert [250, 800, 350, 900] not in exe.clicks
    assert [100, 800, 200, 900] in exe.clicks


def _settlement_ctx(suppressed=None):
    ctx = PerceptionContext(
        resolution=(1920, 1080),
        detections=[_det("btn_confirm", [800, 880, 1000, 960], ocr_text="确认")],
        ocr_tokens=[{"text": "确认", "box": [800, 880, 1000, 960], "center": (900, 920)}],
    )
    if suppressed is not None:
        ctx.extra_info["suppressed_actions"] = list(suppressed)
    return ctx


def test_settlement_confirm_respects_watchdog_suppression():
    node = SettlementStateNode()
    exe = _FakeExecutor()
    res = node.step(_settlement_ctx(["settlement_confirmed"]), exe)
    assert res.action_type == "settlement_suppressed"
    assert exe.clicks == [], "熔断抑制期内绝不连点结算确认"

    exe_ok = _FakeExecutor()
    res_ok = node.step(_settlement_ctx(), exe_ok)
    assert res_ok.action_type == "settlement_confirmed"
    assert exe_ok.clicks, "无抑制时应正常点击结算确认"


# ---------------------------------------------------------------------------
# 3. 商店 A3 统一遵守 buy_score_threshold
# ---------------------------------------------------------------------------
def _a3_plan(pe, score):
    def _fake_score(engine, role, *args, **kwargs):
        return float(score) if role == "万敌" else 50.0

    card = {"role_name": "万敌", "cost": 2, "center": (300, 700), "box": [250, 650, 350, 750]}
    with mock.patch(
        "core.decision.rules.synergy_and_role_rules.SynergyAndRoleRules.evaluate_unified_role_score",
        side_effect=_fake_score,
    ):
        return pe.plan_shop_decision(
            bench_units=_empty_bench(),
            shop_cards=[card],
            field_units=[{"role_name": "遐蝶", "center": (300, 300)}],
            current_gold=40,
            current_pop=8,
            max_pop=8,
            stage="2-4",
            player_hp=90,
        )


def test_shop_a3_qualified_support_never_bypasses_buy_score_threshold():
    pe = _engine()
    pe.main_bond = "召唤"
    pe.derive_main_bond = lambda *args, **kwargs: "召唤"
    pe.is_qualified_support = lambda name: True
    pe._get_effective_role_bonds = lambda canon, raw_input=None: ["黄金大饭店"]
    pe.get_protected_support_names = lambda field, bench: set()

    plan = _a3_plan(pe, 96.7)
    buys = [a for a in plan.get("actions", []) if a.get("action_type") == "buy"]
    assert not [a for a in buys if a.get("role_name") == "万敌"], "A3 绝不绕过 120 门槛买 96.7 分无关卡"

    # 同等标签下超过门槛的强卡仍可正常买入（既有合理语义不回归）
    plan_high = _a3_plan(pe, 130.0)
    bought_high = [a for a in plan_high.get("actions", []) if a.get("action_type") == "buy"]
    assert [a for a in bought_high if a.get("role_name") == "万敌"], "达到门槛的强卡应正常购买"


# ---------------------------------------------------------------------------
# 4. 同角色（中文名/拼音别名）重复卖牌
# ---------------------------------------------------------------------------
def test_duplicate_sell_guard_blocks_same_card_alias_resale():
    pe = _engine()
    board = BoardLedger(policy_engine=pe)
    board.round_num = 3
    board.bench_slots.append(
        BenchSlotState(slot_id=1, role_name="云璃", is_occupied=True, center=(300, 800))
    )
    board.bench_slots.append(
        BenchSlotState(slot_id=2, role_name="乱破", is_occupied=True, center=(600, 800))
    )
    board.mark_sell_attempt("云璃", (300, 800))

    assert board.is_sell_blocked("yl", (305, 802)), "拼音别名必须命中同一张卡的防抖记录"
    assert not board.is_sell_blocked("云璃", (900, 800)), "不同槽位的另一张卡不应被误伤"

    candidate = CombatBidRules.get_eviction_candidate(pe, board)
    assert candidate is not None
    assert candidate.role_name != "云璃", "冷却窗口内绝不重复选中刚卖过的同卡"

    assert not board.is_sell_blocked("云璃", (300, 800), ts=time.time() + 10.0)


def test_ledger_sync_canonicalizes_pinyin_alias_to_chinese_name():
    pe = _engine()
    board = BoardLedger(policy_engine=pe)
    ctx = PerceptionContext(
        resolution=(1920, 1080),
        detections=[
            {"class_name": "slot_bench", "box": [200, 800, 260, 860], "center": (230, 830), "name": "yl", "is_empty": False}
        ],
    )
    board.sync_from_perception(ctx)
    assert board.bench_slots
    assert board.bench_slots[0].role_name == "云璃"


# ---------------------------------------------------------------------------
# 5. 策略/环境确认后淡出冷却
# ---------------------------------------------------------------------------
def _three_card_ctx(card_text):
    cards = [
        _det("slot_shop", [200, 300, 420, 600], ocr_text=card_text),
        _det("slot_shop", [700, 300, 920, 600], ocr_text=card_text),
        _det("slot_shop", [1200, 300, 1420, 600], ocr_text=card_text),
    ]
    confirm = _det("btn_confirm", [860, 880, 1060, 940], ocr_text="确认")
    return PerceptionContext(resolution=(1920, 1080), detections=cards + [confirm])


def test_strategy_confirm_cooldown_blocks_fade_out_free_refresh():
    pe = _engine()
    node = StrategySelectStateNode(policy_engine=pe, board_ledger=BoardLedger(policy_engine=pe))
    _reset_three_card_refresh_state(node)
    ctx = _three_card_ctx("战术义眼")

    exe1 = _FakeExecutor()
    res1 = node.step(ctx, exe1)
    assert res1.action_type == "strategy_selected"
    assert exe1.clicks

    exe2 = _FakeExecutor()
    res2 = node.step(ctx, exe2)
    assert res2.action_type == "strategy_confirm_cooldown"
    assert exe2.clicks == [], "确认后的淡出帧不得再点击任何刷新/确认按钮"


def test_env_confirm_cooldown_blocks_fade_out_free_refresh():
    pe = _engine()
    node = EnvSelectStateNode(policy_engine=pe, board_ledger=BoardLedger(policy_engine=pe))
    _reset_three_card_refresh_state(node)
    ctx = _three_card_ctx("进化算法")

    exe1 = _FakeExecutor()
    res1 = node.step(ctx, exe1)
    assert res1.action_type == "env_selected"

    exe2 = _FakeExecutor()
    res2 = node.step(ctx, exe2)
    assert res2.action_type == "env_confirm_cooldown"
    assert exe2.clicks == []


# ---------------------------------------------------------------------------
# 6. 战斗期 UNKNOWN 静默 + bad_cases 滚动上限 + 菜品穿戴
# ---------------------------------------------------------------------------
def test_combat_window_skips_unknown_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(guards_mod, "_bad_case_dir", lambda: tmp_path / "bad_cases")
    frame = np.zeros((30, 30, 3), dtype=np.uint8)

    runner_combat = SimpleNamespace(
        board_ledger=SimpleNamespace(last_combat_started_ts=time.monotonic()),
        log=lambda msg: None,
        _unknown_since_ts=time.monotonic() - 600.0,
    )
    RunnerGuardMonitor.check_unknown_timeout_snapshot(runner_combat, frame, "unknown")
    bad_dir = tmp_path / "bad_cases"
    assert not bad_dir.exists() or not list(bad_dir.glob("unknown_timeout_*.png"))

    runner_stuck = SimpleNamespace(
        board_ledger=None,
        log=lambda msg: None,
        _unknown_since_ts=time.monotonic() - 600.0,
    )
    RunnerGuardMonitor.check_unknown_timeout_snapshot(runner_stuck, frame, "unknown")
    assert len(list(bad_dir.glob("unknown_timeout_*.png"))) == 1


def test_bad_case_capture_rolling_cap(tmp_path):
    bad_dir = tmp_path / "bad_cases"
    bad_dir.mkdir(parents=True)
    for idx in range(40):
        path = bad_dir / f"unknown_timeout_{idx:02d}.png"
        path.write_bytes(b"x")
        os.utime(path, (1000 + idx, 1000 + idx))
    removed = prune_bad_case_captures(bad_dir, max_files=30)
    assert removed == 10
    remaining = sorted(p.name for p in bad_dir.glob("*.png"))
    assert len(remaining) == 30
    assert "unknown_timeout_39.png" in remaining
    assert "unknown_timeout_00.png" not in remaining


def test_hot_dish_is_wearable_and_recent_equip_memory_prevents_loop():
    from core.decision.mechanics.equipment_catalog import (
        get_item_kind,
        is_consumable_item,
        is_wearable_equipment,
    )

    for name in ("红烧狮子头", "蝶豆糕", "迷境烤红薯"):
        assert is_wearable_equipment(name)
        assert not is_consumable_item(name)
        assert get_item_kind(name) == "equipment"

    em = EquipmentManager()
    slot = FieldSlotState(
        slot_id=0,
        role_name="景元",
        is_occupied=True,
        center=(400, 400),
        visual_items_synced=True,
    )
    em._tracker.record_recent_equip("景元", "红烧狮子头")
    assert "红烧狮子头" in em.get_hero_equipped_items(slot), "写后记忆必须兜底视觉漏检的菜品"

    # 拖拽成功（背包数量减少）后写入近期穿戴记忆，避免同一件装备反复穿戴
    tracker = em._tracker
    tracker.record_pending_equip("红烧狮子头", (10, 20), "景元", 3)
    tracker.reconcile_pending_equip(2, em._catalog)
    assert tracker.recent_equips_for_role("景元") == ["红烧狮子头"]

    # TTL 过期后不再注入
    tracker.recent_equips.clear()
    tracker.record_recent_equip("景元", "红烧狮子头", ts=time.monotonic() - 10_000.0)
    assert tracker.recent_equips_for_role("景元") == []


def test_wrench_detaches_mismatched_support_item_from_main_carry_and_prevents_reequip():
    """主 C（大黑塔）错穿 信心注入器 时，拆装扳手可直接拆主 C 并禁止 信心注入器 回穿，好装不受影响。"""
    from core.decision.equipment_reforge_engine import EquipmentReforgeEngine, ReforgeActionType
    from core.decision.mechanics.equip_transfer_reservation import EquipTransferLedger

    ledger_res = EquipTransferLedger()
    reforge = EquipmentReforgeEngine(transfer_ledger=ledger_res)
    dec = reforge.plan_reforge_and_detachment(
        bag_items=[{"slot_id": 0, "item_name": "拆装扳手"}, {"slot_id": 1, "item_name": "火力风暴潮"}],
        field_units=[
            {"slot_id": 0, "role_name": "大黑塔", "equipped_items": ["高周波电锯", "信心注入器"]},
            {"slot_id": 1, "role_name": "风堇", "equipped_items": []},
        ],
        main_carry_name="大黑塔",
        desired_completed_items=["高周波电锯", "星航履", "火力风暴潮", "杀红眼"],
        round_num=5,
        ts=100.0,
    )
    assert dec.action_type == ReforgeActionType.USE_WRENCH_DETACH
    assert dec.target_role_name == "大黑塔"
    assert dec.detached_item_name == "信心注入器"
    assert ledger_res.is_source_excluded("信心注入器", "大黑塔", ts=101.0, round_num=5)
    assert ledger_res.is_target("信心注入器", "风堇", ts=101.0, round_num=5)
    assert not ledger_res.is_source_excluded("高周波电锯", "大黑塔", ts=101.0, round_num=5)


def test_equipment_manager_routes_confidence_injector_to_support_not_herta():
    """背包中的 信心注入器 绝不因主 C 集中加权被塞给大黑塔，应路由给辅助/生存位（风堇）。"""
    from core.decision.board_ledger import ItemSlotState

    pe = _engine()
    pe.lineup_commitment.commit_guide(
        "g_herta",
        main_bond="群攻",
        carry_roles=["大黑塔"],
        final_roles=["大黑塔", "风堇", "缇宝"],
    )
    em = EquipmentManager(policy_engine=pe)
    board = BoardLedger(policy_engine=pe)
    board.round_num = 6
    board.field_slots = [
        FieldSlotState(slot_id=0, role_name="大黑塔", is_occupied=True, center=(400, 400)),
        FieldSlotState(slot_id=1, role_name="风堇", is_occupied=True, center=(600, 600)),
    ]
    board.unassigned_items = [
        ItemSlotState(slot_id=0, item_name="信心注入器", center=(1600, 400)),
    ]
    actions = em.plan_equipment_actions(board, policy_engine=pe)
    assert actions, "应给出穿装动作"
    assert actions[0]["target_role"] == "风堇", f"信心注入器不应穿给大黑塔，实际穿给了 {actions[0]}"


def test_shop_dock_btn_refresh_num_gold_overlap_and_relabel():
    """复现 2026-12-01/02 实机商店发呆：右下角 num_gold 被误标为第二个 btn_refresh 时，感知与评分器均应稳定判为 SHOP_DECISION。"""
    from core.perception._recognizer.yolo_runtime import sanitize_shop_dock_boxes
    from core.state_machine.base import StateID
    from core.state_machine.nodes.shop_node import DecisionMakeNode
    from core.state_machine.scorer import MultiModalScorer

    w, h = 2560, 1440
    # 场景 A：num_gold 未检出，右下角收起键仅被误检为 btn_refresh（实机 193509）
    raw_boxes_a = [
        (1, 0.979, (2059, 613, 2262, 817), "btn_refresh"),
        (2, 0.974, (305, 1136, 489, 1395), "btn_buy_exp"),
        (0, 0.959, (2207, 982, 2559, 1096), "btn_battle"),
        (1, 0.937, (2076, 1139, 2247, 1387), "btn_refresh"),
    ] + [
        (6, 0.95, (520 + i * 165, 1140, 665 + i * 165, 1295), "slot_bench")
        for i in range(9)
    ] + [
        (7, 0.95, (500 + i * 340, 80, 810 + i * 340, 480), "slot_shop")
        for i in range(5)
    ]
    sanitized_a = sanitize_shop_dock_boxes(raw_boxes_a, w, h)
    cnames_a = [x[3] for x in sanitized_a]
    assert cnames_a.count("btn_refresh") == 1
    assert cnames_a.count("num_gold") == 1

    # 场景 B：num_gold 与伪 btn_refresh 重叠（IoU≈0.99，实机 134021）
    raw_boxes_b = list(raw_boxes_a) + [(3, 0.762, (2077, 1138, 2247, 1386), "num_gold")]
    sanitized_b = sanitize_shop_dock_boxes(raw_boxes_b, w, h)
    cnames_b = [x[3] for x in sanitized_b]
    assert cnames_b.count("btn_refresh") == 1
    assert cnames_b.count("num_gold") == 1

    # 即使未经过 yolo_runtime，直接将原始重复检测框送入 MultiModalScorer 与 DecisionMakeNode 也应正确识别并选键
    raw_dets_a = [
        {
            "class_name": cn,
            "conf": conf,
            "box": list(box),
            "center": [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2],
        }
        for _cid, conf, box, cn in raw_boxes_a
    ]
    ctx_a = PerceptionContext(detections=raw_dets_a, resolution=(w, h))
    shop_score = float(MultiModalScorer.evaluate_state(StateID.SHOP_DECISION, ctx_a))
    assert shop_score >= 0.90, f"商店双 btn_refresh 误检应仍判为 SHOP_DECISION，实际={shop_score}"

    exp_btn, ref_btn, gold_btn = DecisionMakeNode._pick_shop_dock_buttons(raw_dets_a, ctx_a)
    assert exp_btn is not None
    assert ref_btn is not None and ref_btn["box"] == [2059, 613, 2262, 817]
    assert gold_btn is not None and gold_btn["box"] == [2076, 1139, 2247, 1387]


def test_full_bench_immediate_merge_buy_allowed_and_executes():
    """备战席 9/9 满员时，若商店出现可直接三合一升星的场上/有价值角色（如 灵砂），应直接购买合成而不必先卖牌或卡死。"""
    from core.state_machine.nodes.shop_node import DecisionMakeNode

    pe = _engine()
    ledger = BoardLedger(policy_engine=pe)
    ledger.current_gold = 18
    ledger.max_capacity = 8
    ledger.current_pop = 1
    ledger.field_slots = [
        FieldSlotState(slot_id=0, role_name="灵砂", star=1, is_occupied=True, center=(900, 500)),
    ]
    bench_names = ["灵砂", "大黑塔", "风堇", "缇宝", "那刻夏", "刻律德菈", "赛飞儿", "罗刹", "知更鸟"]
    ledger.bench_slots = [
        BenchSlotState(
            slot_id=i,
            role_name=rn,
            star=1,
            is_occupied=True,
            center=(550 + i * 120, 950),
        )
        for i, rn in enumerate(bench_names)
    ]
    shop_cards = [
        {
            "class_name": "slot_shop",
            "name": "灵砂",
            "cost": 1,
            "box": [480, 100, 760, 460],
            "center": [620, 280],
        }
    ]
    plan = pe.plan_shop_decision(
        bench_units=ledger.bench_slots,
        shop_cards=shop_cards,
        field_units=ledger.field_slots,
        current_gold=18,
        current_pop=1,
        max_pop=8,
        board_ledger=ledger,
    )
    assert plan["actions"], "满席可三合一升星时必须给出动作"
    act0 = plan["actions"][0]
    assert act0["action_type"] == "buy"
    assert act0.get("immediate_merge") is True
    assert act0["role_name"] == "灵砂"

    # 验证 DecisionMakeNode 与 BoardLedger.record_shop_buy 端到端放行并完成乐观升星腾位
    node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
    clicked = []

    class _DummyExec:
        def click(self, x, y, **kwargs):
            clicked.append((x, y))
            return True

        def drag(self, *args, **kwargs):
            return True

    dets = list(shop_cards) + [
        {"class_name": "btn_refresh", "conf": 0.98, "box": [1600, 480, 1750, 620], "center": [1675, 550]},
        {"class_name": "btn_buy_exp", "conf": 0.98, "box": [220, 860, 360, 1040], "center": [290, 950]},
        {"class_name": "num_gold", "conf": 0.90, "box": [1560, 860, 1700, 1040], "center": [1630, 950]},
    ]
    ctx = PerceptionContext(detections=dets, resolution=(1920, 1080))
    # 防止 sync_from_perception 清空手工构造的台账
    ledger.sync_from_perception = lambda *a, **kw: None
    res = node.step(ctx, _DummyExec())
    assert res.success is True
    assert res.action_type == "shop_buy"
    assert clicked == [(620, 280)]
    assert ledger.field_slots[0].star == 2
    assert any(not b.is_occupied for b in ledger.bench_slots), "满席三合一后应腾出被消耗的备战席槽位"


def test_full_bench_unsellable_slot_backs_off_instead_of_looping():
    """备战席满员且某槽位被规则锁定无法售出时，shop_node 必须记录失败防抖并顺延/收起商店，绝不死循环。"""
    from core.state_machine.nodes.shop_node import DecisionMakeNode

    pe = _engine()
    ledger = BoardLedger(policy_engine=pe)
    ledger.current_gold = 0
    ledger.max_capacity = 5
    ledger.current_pop = 5
    ledger.rule_locked_bench_roles.add("佩拉")
    ledger.bench_slots = [
        BenchSlotState(slot_id=i, role_name="佩拉", star=1, is_occupied=True, center=(550 + i * 110, 950))
        for i in range(9)
    ]
    ledger.sync_from_perception = lambda *a, **kw: None

    node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)

    class _DummyExec:
        def click(self, x, y, **kwargs):
            return True

        def drag(self, *args, **kwargs):
            return True

    dets = [
        {"class_name": "btn_refresh", "conf": 0.98, "box": [1600, 480, 1750, 620], "center": [1675, 550]},
        {"class_name": "btn_buy_exp", "conf": 0.98, "box": [220, 860, 360, 1040], "center": [290, 950]},
        {"class_name": "num_gold", "conf": 0.90, "box": [1560, 860, 1700, 1040], "center": [1630, 950]},
    ]
    ctx = PerceptionContext(detections=dets, resolution=(1920, 1080))
    # 最多尝试完 8 个可检槽位后必然收敛到 shop_close（绝不会无限卡在同一槽位）
    seen_close = False
    for _ in range(12):
        r = node.step(ctx, _DummyExec())
        if r.action_type == "shop_close":
            seen_close = True
            break
        assert r.action_type == "bench_cleanup_sell_blocked"
    assert seen_close, "全席不可售时必须在有限步内收敛为 shop_close 而不是原地发呆死循环"


# ---------------------------------------------------------------------------
# 7. 幕间茶歇：点选选项后标注框重合/漏检，也必须直接点「确定/确认」（不再原地重选选项）
# ---------------------------------------------------------------------------
def _tea_partner():
    return {
        "class_name": "slot_partner",
        "box": [120, 220, 600, 840],
        "center": (360, 530),
        "conf": 0.93,
    }


def _tea_btn(box, text="", class_name="btn_battle"):
    return {
        "class_name": class_name,
        "box": list(box),
        "center": ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2),
        "conf": 0.90,
        "ocr_text": text,
    }


def _tea_select_frame():
    """3 个选项（增益 x2 + 返回）的选择页帧。"""
    return PerceptionContext(
        resolution=(1920, 1080),
        detections=[
            _tea_partner(),
            _tea_btn([1000, 400, 1600, 500], "聊一聊"),
            _tea_btn([1000, 540, 1600, 640], "摇一摇"),
            _tea_btn([1000, 680, 1600, 780], "返回"),
        ],
    )


def test_tea_break_confirm_uses_recorded_box_when_boxes_shift_and_overlap():
    """Bug 1 主回归：点选后当帧标注框整体重排/重合、又无 OCR「确定」时，仍直接点已选选项框右侧确认区。"""
    from core.state_machine.nodes.tea_break_node import TeaBreakStateNode

    node = TeaBreakStateNode()
    exe = _FakeExecutor()
    select_frame = _tea_select_frame()
    r1 = node.step(select_frame, exe)
    assert r1.action_type == "tea_break_select_option"
    assert node._pending_option is not None
    # click_target 走 click_box，记录的是选项框本身（最靠上的非返回选项）
    assert exe.clicks[-1] == [1000, 400, 1600, 500], "第 1 帧应点选最靠上的非返回选项"

    # 第 2 帧：卡片整体下移重排（与已选框完全不重叠）且 OCR 文本缺失（标注框重合/漏检典型场景）
    shifted_frame = PerceptionContext(
        resolution=(1920, 1080),
        detections=[
            _tea_partner(),
            _tea_btn([1000, 760, 1600, 860]),
            _tea_btn([1000, 880, 1600, 960]),
            _tea_btn([1000, 990, 1600, 1060]),
        ],
    )
    r2 = node.step(shifted_frame, exe)
    assert r2.action_type == "tea_break_confirm_option", (
        f"点选选项后必须直接二次确认，绝不再重选选项，实际={r2.action_type}"
    )
    assert node._pending_option is None
    # 点击落在「第 1 帧记录的原选项框」内部右侧确认区（x1 + 0.85*w），而不是当帧任意卡片
    assert exe.clicks[-1] == [1510, 450], f"应点击记录框右侧确认区，实际={exe.clicks[-1]}"


def test_tea_break_confirm_short_text_button_found_even_if_misclassified():
    """确认键被 YOLO 误标成非按钮类别时，仍能用「短文本 + 确认词」定位并点击。"""
    from core.state_machine.nodes.tea_break_node import TeaBreakStateNode

    node = TeaBreakStateNode()
    exe = _FakeExecutor()
    node.step(_tea_select_frame(), exe)

    frame = PerceptionContext(
        resolution=(1920, 1080),
        detections=[
            _tea_partner(),
            _tea_btn([1450, 930, 1820, 1010], "点击空白处继续"),
            # 独立「确定」按钮被误标为 slot_shop（非 btn_battle/btn_confirm）
            _tea_btn([1290, 560, 1350, 610], "确定", class_name="slot_shop"),
        ],
    )
    res = node.step(frame, exe)
    assert res.action_type == "tea_break_confirm_option"
    assert exe.clicks[-1] == [1290, 560, 1350, 610], f"应点击误标类别的确定按钮，实际={exe.clicks[-1]}"


def test_tea_break_pending_without_any_button_uses_confirm_anchor_fallback():
    """已点选选项但整帧按钮漏检：连续 3 帧后按右下角「确定」固定锚点兜底点击，而不是重新选选项。"""
    from core.state_machine.nodes.tea_break_node import TeaBreakStateNode

    node = TeaBreakStateNode()
    exe = _FakeExecutor()
    node.step(_tea_select_frame(), exe)

    empty_frame = PerceptionContext(
        resolution=(1920, 1080), detections=[_tea_partner()]
    )
    assert node.step(empty_frame, exe).action_type == "tea_break_wait"
    assert node.step(empty_frame, exe).action_type == "tea_break_wait"
    res = node.step(empty_frame, exe)
    assert res.action_type == "tea_break_confirm_option", f"实际={res.action_type}"
    assert exe.clicks[-1] == [1622, 977], f"应点击右下角确定锚点，实际={exe.clicks[-1]}"


def test_tea_break_scorer_tolerates_confirm_button_extra_btn_battle():
    """点选选项后展开的「确定」按钮会额外产生 btn_battle；上限放宽后仍必须判为 TEA_BREAK。"""
    from core.state_machine import MultiModalScorer, StateID

    frame = PerceptionContext(
        resolution=(1920, 1080),
        detections=[
            _tea_partner(),
            _tea_btn([1000, 320, 1600, 420], "聊一摇"),
            _tea_btn([1000, 460, 1600, 560], "摇一摇"),
            _tea_btn([1000, 600, 1600, 700], "返回"),
            _tea_btn([1460, 740, 1580, 800], "确定"),
            _tea_btn([1000, 820, 1180, 880], "确认"),
        ],
    )
    assert float(MultiModalScorer.evaluate_state(StateID.TEA_BREAK, frame)) >= 0.95


# ---------------------------------------------------------------------------
# 8. 列车商店 vs 真实商店：主特征优先级区分 + 列车商店专用关闭（绝不点 num_gold 收起）
# ---------------------------------------------------------------------------
_NUM_GOLD_BOX = (920, 960, 1020, 1010)


def _clicked_num_gold(clicks, box=_NUM_GOLD_BOX) -> bool:
    """判断点击序列里是否点到右下角 num_gold「收起」区域（支持 box 与单点两种记录形式）。"""
    x1, y1, x2, y2 = box
    for click in clicks:
        if not isinstance(click, list):
            continue
        if len(click) == 4:
            if [float(v) for v in click] == [float(x1), float(y1), float(x2), float(y2)]:
                return True
            cx, cy = (click[0] + click[2]) / 2.0, (click[1] + click[3]) / 2.0
        elif len(click) == 2:
            cx, cy = click[0], click[1]
        else:
            continue
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return True
    return False


def _bench_row(count: int = 6):
    return [
        _det(
            "slot_bench",
            [180 + i * 130, 860, 290 + i * 130, 970],
            is_empty=(i >= 2),
            name=("三月七" if i == 0 else "empty"),
        )
        for i in range(count)
    ]


def _train_shop_modal_ctx(*, power_text="开拓力 45", with_special=True,
                          items=("星期日", "瓦尔特", "三月七", "前台强度Ⅰ"), leak_bg=True):
    dets = []
    if with_special:
        dets.append(_det("slot_special_shop", [40, 110, 190, 175], ocr_text=power_text))
    for i, title in enumerate(items):
        dets.append(
            _det(
                "slot_shop",
                [300 + i * 310, 360, 560 + i * 310, 680],
                name="empty",
                similarity=0.25,
                ocr_text=title,
            )
        )
    if leak_bg:
        dets.extend(_bench_row(6))
        dets.append(_det("btn_refresh", [1520, 820, 1660, 890], ocr_text="刷新"))
        dets.append(_det("btn_buy_exp", [140, 820, 280, 890], ocr_text="升级"))
        dets.append(_det("num_gold", [920, 960, 1020, 1010], ocr_text="20"))
        dets.append(_det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    return PerceptionContext(resolution=(1920, 1080), detections=dets)


def _regular_shop_ctx(*, with_special_hud=False):
    names = ("黄泉", "砂金", "知更鸟", "黑天鹅", "花火")
    dets = [
        _det(
            "slot_shop",
            [260 + i * 280, 520, 500 + i * 280, 760],
            name=names[i],
            similarity=0.94,
            ocr_text=names[i],
        )
        for i in range(5)
    ]
    dets.extend(_bench_row(6))
    dets.append(_det("btn_refresh", [1520, 820, 1660, 890], ocr_text="刷新"))
    dets.append(_det("btn_buy_exp", [140, 820, 280, 890], ocr_text="升级"))
    dets.append(_det("num_gold", [920, 960, 1020, 1010], ocr_text="30"))
    dets.append(_det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    if with_special_hud:
        # 开拓银轨激活后常驻左上角开拓力徽章：常规金币商店绝不能被判成列车商店
        dets.append(_det("slot_special_shop", [40, 110, 190, 175], ocr_text="开拓力 40"))
    return PerceptionContext(resolution=(1920, 1080), detections=dets)


def test_shop_surface_classification_separates_train_and_regular_shop():
    from core.state_machine.nodes.modals.train_shop import (
        SHOP_SURFACE_REGULAR,
        SHOP_SURFACE_TRAIN,
        classify_shop_surface,
    )

    assert classify_shop_surface(_train_shop_modal_ctx()) == SHOP_SURFACE_TRAIN
    assert classify_shop_surface(_regular_shop_ctx()) == SHOP_SURFACE_REGULAR
    # 常驻开拓力 HUD + 高置信常规角色卡 -> 仍是真实商店
    assert classify_shop_surface(_regular_shop_ctx(with_special_hud=True)) == SHOP_SURFACE_REGULAR
    # 标题强词（弹窗遮挡开拓力徽章）-> 列车商店
    title_ctx = _train_shop_modal_ctx(with_special=False, items=("星穹列车，跃迁！", "列车 姬子·启行"))
    assert classify_shop_surface(title_ctx) == SHOP_SURFACE_TRAIN


def test_train_shop_close_rotates_strategies_and_never_clicks_num_gold():
    from core.state_machine.nodes.modals.train_shop import (
        close_train_shop_popup,
        reset_train_shop_close_streak,
    )

    ctx = _train_shop_modal_ctx()
    ledger = BoardLedger()
    reset_train_shop_close_streak(ledger)
    exe = _FakeExecutor()
    strategies = []
    for _ in range(5):
        _ok, strat = close_train_shop_popup(exe, ctx, board_ledger=ledger)
        strategies.append(strat)

    assert strategies[0] == "esc", "无 OCR 关闭按钮时首帧应直接 ESC 关闭弹窗"
    assert "x_anchor" in strategies and "x_anchor_alt" in strategies
    assert len(set(strategies)) >= 3, f"关闭策略必须按轮换推进，实际={strategies}"
    assert not _clicked_num_gold(exe.clicks), (
        f"列车商店绝不能点右下角 num_gold「收起」，实际点击={exe.clicks}"
    )


def test_train_shop_close_prefers_detected_exit_button():
    from core.state_machine.nodes.modals.train_shop import (
        close_train_shop_popup,
        reset_train_shop_close_streak,
    )

    ctx = _train_shop_modal_ctx(leak_bg=False)
    ctx.detections.append(_det("btn_confirm", [840, 900, 1060, 970], ocr_text="离开"))
    ledger = BoardLedger()
    reset_train_shop_close_streak(ledger)
    exe = _FakeExecutor()
    ok, strat = close_train_shop_popup(exe, ctx, board_ledger=ledger)
    assert ok is True
    assert strat == "ocr_button"
    assert exe.clicks[-1] == [840, 900, 1060, 970]


def test_shop_node_closes_train_shop_via_dedicated_path_not_num_gold():
    """列车商店弹窗（开拓力徽章被遮挡）在 shop_node 中必须走弹窗专用关闭，绝不点 num_gold。"""
    from core.state_machine.nodes.modals.train_shop import TrainShopHandler

    pe = _engine()
    ledger = BoardLedger(policy_engine=pe)
    ledger.current_gold = 20
    ledger.current_pop = 3
    ledger.max_capacity = 8
    ledger.round_num = 2
    node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
    # 弹窗遮挡开拓力徽章：左右两路已知弹窗调度都拿不到列车商店插件（模拟羁绊/标题未同步）
    ctx = _train_shop_modal_ctx(with_special=False, items=("星穹列车，跃迁！", "瓦尔特"))
    exe = _FakeExecutor()
    with mock.patch.object(TrainShopHandler, "match", return_value=None):
        res = node.step(ctx, exe)
    assert res.action_type == "shop_close", f"实际={res.action_type}"
    assert "列车商店" in res.message
    assert not _clicked_num_gold(exe.clicks), (
        f"列车商店卡住时绝不能点 num_gold「收起」，实际点击={exe.clicks}"
    )


def test_shop_node_regular_shop_still_closes_with_num_gold():
    pe = _engine()
    ledger = BoardLedger(policy_engine=pe)
    ledger.current_gold = 20
    ledger.current_pop = 3
    ledger.max_capacity = 8
    ledger.round_num = 2
    node = DecisionMakeNode(policy_engine=pe, board_ledger=ledger)
    ctx = _regular_shop_ctx()
    exe = _FakeExecutor()
    forced = {"actions": [{"action_type": "shop_close"}], "buy_indices": []}
    with mock.patch.object(pe, "plan_shop_decision", return_value=forced):
        res = node.step(ctx, exe)
    assert res.action_type == "shop_close"
    assert "金币" in res.message
    assert _clicked_num_gold(exe.clicks), f"真实商店必须点 num_gold 收起，实际={exe.clicks}"


# ---------------------------------------------------------------------------
# 9. 备战席角色身上的装备绝不进入 unassigned_items（右侧背包闲置装备）
# ---------------------------------------------------------------------------
def _nine_bench_dets():
    """9 格备战席：最右槽位中心 x=1500 已越过 right_zone(0.75*1920=1440)。"""
    dets = []
    for i in range(9):
        x = 380 + i * 140
        occupied = i == 8
        dets.append(
            _det(
                "slot_bench",
                [x - 55, 930, x + 55, 1035],
                name=("风堇" if occupied else "empty"),
                is_empty=(not occupied),
            )
        )
    return dets


def test_bench_character_equipment_never_becomes_unassigned_item():
    """Bug 3 主回归：最右备战席角色正下方/右侧（已越过 right_zone）的装备必须归入该角色，绝不进 unassigned。"""
    pe = _engine()
    ledger = BoardLedger(policy_engine=pe)
    owned_item = _det("slot_item", [1495, 1010, 1555, 1070], name="折叠小刀", is_empty=False)
    bag_item = _det("slot_item", [1650, 300, 1710, 360], name="和平手枪", is_empty=False)
    ctx = PerceptionContext(
        resolution=(1920, 1080),
        detections=_nine_bench_dets() + [owned_item, bag_item],
    )
    ledger.sync_from_perception(ctx)

    bench_occupied = [b for b in ledger.bench_slots if b.is_occupied]
    assert bench_occupied, "最右备战席角色必须被识别"
    assert "折叠小刀" in bench_occupied[0].equipped_items, (
        f"备战席角色装备归属失败：{bench_occupied[0].equipped_items}"
    )
    unassigned_names = [it.item_name for it in ledger.unassigned_items]
    assert "折叠小刀" not in unassigned_names, f"备战席角色装备严禁进入闲置装备：{unassigned_names}"
    assert unassigned_names == ["和平手枪"], f"右侧背包真实闲置装备仍应保留：{unassigned_names}"
    assert [it.item_name for it in ledger.item_slots] == ["和平手枪"]


def test_unassigned_guard_keeps_equipment_manager_from_re_dragging_bench_gear():
    """端到端：台账同步后装备引擎不应把备战席角色已穿装备当闲置装备再拖一次。"""
    pe = _engine()
    ledger = BoardLedger(policy_engine=pe)
    ledger.round_num = 5
    owned_item = _det("slot_item", [1495, 1010, 1555, 1070], name="折叠小刀", is_empty=False)
    ctx = PerceptionContext(
        resolution=(1920, 1080), detections=_nine_bench_dets() + [owned_item]
    )
    ledger.sync_from_perception(ctx)
    assert ledger.unassigned_items == []

    em = EquipmentManager(policy_engine=pe)
    actions = em.plan_equipment_actions(ledger, policy_engine=pe)
    if actions:
        assert all(a.get("item_name") != "折叠小刀" for a in actions), (
            f"绝不应对备战席角色已穿装备再次拖拽穿戴：{actions}"
        )


def test_field_character_equipment_in_right_zone_stays_owned():
    """战场角色（后排靠右）挂点装备同样不得被判为闲置装备。"""
    pe = _engine()
    ledger = BoardLedger(policy_engine=pe)
    front = _det("slot_front", [1440, 700, 1560, 810], name="阿格莱雅", similarity=0.95, is_empty=False)
    owned_item = _det("slot_item", [1470, 780, 1530, 840], name="轮滑鞋", is_empty=False)
    ctx = PerceptionContext(resolution=(1920, 1080), detections=[front, owned_item])
    ledger.sync_from_perception(ctx)

    assert ledger.unassigned_items == [], (
        f"战场角色装备不得进入闲置装备：{[it.item_name for it in ledger.unassigned_items]}"
    )
    field_occ = [f for f in ledger.field_slots if f.is_occupied]
    assert field_occ and "轮滑鞋" in field_occ[0].equipped_items
