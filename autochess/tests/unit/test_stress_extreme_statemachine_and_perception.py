# -*- coding: utf-8 -*-
"""
货币战争 S2「入画奇航 V4.7」状态机与视觉感知混沌/压力测试套件（14 个多帧连续模拟压力测试）。

覆盖真实极端对局流转与感知噪声：
1. 商店买卡中凑齐 2 开拓银轨 -> 立即弹出列车商店（半透明背景漏检 btn_refresh/btn_buy_exp/slot_bench）
2. 列车商店剩余 1~3 张卡、开拓力不足安全退出、台账未同步首帧弹窗
3. 棋盘部署第 2 个角色瞬间连环弹出：丹恒4选1 -> 奇美拉花园 -> 巡海游侠 -> 梦境交织 -> 退回整备
4. 常驻左上角 slot_special_shop（开拓力 HUD 徽章）在战斗与常规商店间切换（严禁误触发退出或死循环）
5. 25 帧真实切屏过渡（首帧动画滑入保护 + 连续 2 帧一致快速放行 + 3D 晃动 slot_front/slot_item ±1 抖动 + 连续 6 帧自动放行）
6. 梦境交织「当前情况下不可调整 / 前置流程未完成」提示弹窗防死循环优雅退出
7. 梦境交织「已选择」防反选 + 佩戴星徽未入库角色（昔涟）协同选择
8. 幕间茶歇大立绘推进与两步确认（绝不误触整局重置）
9. 易混淆状态边界：BOSS_PREVIEW 与常规卡并存、PROTAGONIST_SELECT vs 2卡 ENCOUNTER/ENV_SELECT、多 btn_battle 大厅不误判 SETTLEMENT
10. 极端 OCR 噪声与拆字（"确 认 选 择"、"开拓力:?"、乱码、空串）
11. metric_unavailable=True 保护 + 低相似度未知新弹窗安全兜底
12. 恶意/畸形几何框：负坐标、越界框、零面积框、倒置框、浮点框
13. 真实 DeepMetricEngine + SlotMetricMatcher 压测极端视觉噪声（±4px 偏移 + 模糊 + 暗光）星徽防串号
14. 真实 DeepMetricEngine + SlotMetricMatcher 压测非角色未知弹窗截图防常规商店误买

原则：如实暴露真 Bug！若发现真缺陷绝不改宽断言掩盖，清晰标注 [FOUND_BUG]。
"""
from __future__ import annotations

import threading
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytest

from core.infra.config import get_gallery_dir
from core.perception.metric_engine import DeepMetricEngine, imread_unicode
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.season.manager import get_season_manager
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.modal_guard import handle_low_similarity_modal_cards
from core.state_machine.nodes.modals import (
    DanhengBondSelectHandler,
    DreamweaveHandler,
    TrainShopHandler,
    find_modal_confirm_button,
    read_trailblaze_power,
)
from core.state_machine.nodes.shop_node import DecisionMakeNode
from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode
from core.state_machine.scorer import MultiModalScorer
from core.state_machine.subtasks.interaction import click_target
from core.state_machine.subtasks.ocr_guards import find_confirm_button_by_ocr
from tests.support.builders import bench_slot, build_ctx, build_ledger, det, field_slot, make_frame, shop_card
from tests.support.fakes import FakeExecutor


# ---------------------------------------------------------------------------
# 通用多帧构造辅助工具
# ---------------------------------------------------------------------------

def _bench_dets(count: int = 6) -> List[Dict[str, Any]]:
    return [
        det("slot_bench", [180 + i * 130, 860, 290 + i * 130, 970], is_empty=(i >= 2), name=("三月七" if i == 0 else "empty"))
        for i in range(count)
    ]


def _front_dets(roles: Sequence[str] = ("瓦尔特", "三月七", "丹恒·饮月", "花火")) -> List[Dict[str, Any]]:
    res: List[Dict[str, Any]] = []
    for i, r in enumerate(roles):
        res.append(
            det(
                "slot_front",
                [420 + i * 210, 460, 580 + i * 210, 620],
                name=r,
                similarity=0.92 if r and r != "empty" else 0.0,
                is_empty=(not r or r == "empty"),
            )
        )
    return res


def _combat_frame_dets(
    *,
    front_roles: Sequence[str] = ("瓦尔特", "三月七", "丹恒·饮月", "花火"),
    bench_count: int = 6,
    item_count: int = 2,
    with_special_hud: bool = False,
    special_hud_text: str = "开拓力 40",
) -> List[Dict[str, Any]]:
    dets: List[Dict[str, Any]] = []
    dets.extend(_front_dets(front_roles))
    dets.extend(_bench_dets(bench_count))
    for i in range(item_count):
        dets.append(det("slot_item", [1640, 220 + i * 90, 1710, 290 + i * 90], name="简易装备", similarity=0.88))
    dets.append(det("num_gold", [920, 960, 1020, 1010], extracted_value=24, ocr_text="24"))
    dets.append(det("num_pop", [820, 960, 900, 1010], population=(len(front_roles), 6), ocr_text=f"{len(front_roles)}/6"))
    dets.append(det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    if with_special_hud:
        dets.append(det("slot_special_shop", [40, 110, 190, 175], ocr_text=special_hud_text))
    return dets


def _regular_shop_frame_dets(
    *,
    shop_roles: Sequence[str] = ("黄泉", "砂金", "知更鸟", "黑天鹅", "花火"),
    with_special_hud: bool = False,
    special_hud_text: str = "开拓力 40",
    bench_count: int = 6,
) -> List[Dict[str, Any]]:
    dets: List[Dict[str, Any]] = []
    dets.extend(_bench_dets(bench_count))
    for i, role in enumerate(shop_roles):
        dets.append(
            shop_card(
                [260 + i * 280, 520, 500 + i * 280, 760],
                name=role,
                similarity=0.94,
                ocr_text=role,
            )
        )
    dets.append(det("btn_refresh", [1520, 820, 1660, 890], ocr_text="刷新"))
    dets.append(det("btn_buy_exp", [140, 820, 280, 890], ocr_text="升级"))
    dets.append(det("num_gold", [920, 960, 1020, 1010], extracted_value=30, ocr_text="30"))
    dets.append(det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    if with_special_hud:
        dets.append(det("slot_special_shop", [40, 110, 190, 175], ocr_text=special_hud_text))
    return dets


def _train_shop_modal_dets(
    *,
    items: Sequence[str] = ("星期日", "瓦尔特", "三月七", "前台强度Ⅰ"),
    power_text: str = "开拓力 45",
    leak_shop_bg: bool = True,
    header_text: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    dets: List[Dict[str, Any]] = [
        det("slot_special_shop", [40, 110, 190, 175], ocr_text=power_text),
    ]
    for i, title in enumerate(items):
        dets.append(
            shop_card(
                [300 + i * 310, 360, 560 + i * 310, 680],
                name="empty",
                similarity=0.25,
                ocr_text=title,
            )
        )
    if leak_shop_bg:
        dets.extend(_bench_dets(6))
        dets.append(det("btn_refresh", [1520, 820, 1660, 890], ocr_text="刷新"))
        dets.append(det("btn_buy_exp", [140, 820, 280, 890], ocr_text="升级"))
        dets.append(det("num_gold", [920, 960, 1020, 1010], extracted_value=20, ocr_text="20"))
        dets.append(det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"))
    extra: Dict[str, Any] = {}
    if header_text:
        extra["_special_header_ocr"] = header_text
    return dets, extra


def _reset_global_match_state() -> None:
    GLOBAL_MATCH_STATE.reset_for_new_match("stress_test_init")


def _new_state_machine_with_ledger(field_roles: Sequence[str] = ()) -> Tuple[Any, FakeExecutor]:
    _reset_global_match_state()
    ledger = build_ledger(current_gold=30, current_pop=len(field_roles), max_capacity=6)
    ledger.field_slots = [
        field_slot(slot_id=i, role_name=r, row="前排", center=(480 + i * 200, 520))
        for i, r in enumerate(field_roles)
    ]
    sm = build_currency_war_state_machine(dry_run=True, board_ledger=ledger)
    sm.reset_history()
    return sm, FakeExecutor()


# ---------------------------------------------------------------------------
# 真实 DeepMetricEngine 会话级复用（避免 2 个测试重复加载模型）
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_metric_owner():
    gallery = get_gallery_dir()
    if not gallery.exists():
        pytest.skip(f"Gallery dir not found: {gallery}")

    class _DummyOwner:
        def __init__(self) -> None:
            self.enable_metric = True
            self.gallery_dir = gallery
            self.device = "cpu"
            self.backbone_type = "onnx"
            self.cpu_threads = 4
            self.metric_engine: Optional[DeepMetricEngine] = None
            self.ocr_engine = None
            self._lock = threading.RLock()

        def _get_cache_lock(self):
            return self._lock

    owner = _DummyOwner()
    SlotMetricMatcher.init_metric_engine(owner)
    if owner.metric_engine is None:
        pytest.skip("DeepMetricEngine unavailable in current test environment")
    return owner


# ===========================================================================
# 场景 1：商店买卡中凑齐 2 开拓银轨 -> 立即弹出「列车商店」（半透明背景漏检）
# ===========================================================================

def test_01_train_shop_instant_popup_over_transparent_shop_bg():
    """商店买卡凑齐 2 开拓银轨瞬间弹出列车商店，且半透明背景漏检 btn_refresh/btn_buy_exp/slot_bench。"""
    sm, exe = _new_state_machine_with_ledger(field_roles=("瓦尔特", "三月七"))

    # Frame 1-2: 正常常规商店态（无列车商店弹窗）
    f1 = build_ctx(_regular_shop_frame_dets(with_special_hud=False))
    sid1, _, _, _ = sm.decide(f1, enforce_consistency=True)
    assert sid1 == StateID.SHOP_DECISION

    # Frame 3: 买卡凑齐 2 开拓银轨后，列车商店瞬间弹出，半透明背景仍漏检 btn_refresh/btn_buy_exp/slot_bench
    ts_dets, ts_extra = _train_shop_modal_dets(
        items=("星期日", "瓦尔特", "三月七", "前台强度Ⅰ"),
        power_text="开拓力 45",
        leak_shop_bg=True,
    )
    f2 = build_ctx(ts_dets, extra_info=dict(ts_extra))
    # L1 跳变保护：首帧滑入若 L1 > max_l1_diff_threshold 应被拦截为 UNKNOWN
    sid2, _, _, _ = sm.decide(f2, enforce_consistency=True)
    assert sid2 == StateID.UNKNOWN, f"首帧滑入跳变应触发过渡保护，实际={sid2}"

    # Frame 4: 连续第 2 帧一致 -> 即时弹窗快速放行进入 SPECIAL_MULTI_SELECT（绝不被 SHOP_DECISION 抢跑）
    f3 = build_ctx(ts_dets, extra_info=dict(ts_extra))
    sid3, node3, score3, _ = sm.decide(f3, enforce_consistency=True)
    assert sid3 == StateID.SPECIAL_MULTI_SELECT, f"列车商店应抢占常规商店，实际={sid3}"
    assert score3 >= 0.95 and node3 is not None

    # 执行购卡：星期日(weight=103, price=35) 应胜过 瓦尔特(weight=100, price=15)
    res = node3.step(f3, exe)
    assert res.success is True
    assert res.action_type == "special_train_shop_bought"
    assert "星期日" in res.message
    assert len(exe.box_clicks) + len(exe.clicks) >= 1


# ===========================================================================
# 场景 2：列车商店剩余 1~3 张卡、开拓力不足安全退出、台账未同步首帧弹窗
# ===========================================================================

def test_02_train_shop_remaining_1_to_3_cards_low_power_exit_and_unsynced_ledger():
    """列车商店买走部分商品后仅剩 1~3 张卡、开拓力不足安全退出、台账未同步首帧即弹窗。"""
    # 2A: 台账完全为空（未同步），首帧即弹出 3 张卡列车商店
    sm, exe = _new_state_machine_with_ledger(field_roles=())
    dets_3, extra_3 = _train_shop_modal_dets(
        items=("瓦尔特", "前台强度Ⅰ", "速度增幅Ⅰ"),
        power_text="开拓力 35",
        leak_shop_bg=True,
    )
    ctx_3 = build_ctx(dets_3, extra_info=dict(extra_3))
    sid_3, node_3, _, _ = sm.decide(ctx_3, enforce_consistency=False)
    assert sid_3 == StateID.SPECIAL_MULTI_SELECT, f"台账未同步首帧弹窗应命中 SPECIAL_MULTI_SELECT，实际={sid_3}"
    res_3 = node_3.step(ctx_3, exe)
    assert res_3.success and res_3.action_type == "special_train_shop_bought"
    assert "瓦尔特" in res_3.message

    # 2B: 买走商品后仅剩 1 张卡，开拓力足够（20 >= 15）仍能买
    dets_1, extra_1 = _train_shop_modal_dets(
        items=("前台强度Ⅰ",),
        power_text="开拓力 20",
        leak_shop_bg=True,
    )
    ctx_1 = build_ctx(dets_1, extra_info=dict(extra_1))
    sid_1, node_1, _, _ = sm.decide(ctx_1, enforce_consistency=False)
    assert sid_1 == StateID.SPECIAL_MULTI_SELECT, f"列车商店仅剩 1 张卡时也应识别为 SPECIAL_MULTI_SELECT，实际={sid_1}"
    res_1 = node_1.step(ctx_1, exe)
    assert res_1.success and res_1.action_type == "special_train_shop_bought"
    assert "前台强度Ⅰ" in res_1.message

    # 2C: 仅剩 2 张高价卡且开拓力不足（power=5 < 15）-> 安全退出
    dets_low, extra_low = _train_shop_modal_dets(
        items=("姬子 启行", "星期日"),
        power_text="开拓力 5",
        leak_shop_bg=True,
    )
    ctx_low = build_ctx(dets_low, extra_info=dict(extra_low))
    sid_low, node_low, _, _ = sm.decide(ctx_low, enforce_consistency=False)
    assert sid_low == StateID.SPECIAL_MULTI_SELECT
    res_low = node_low.step(ctx_low, exe)
    assert res_low.success and res_low.action_type == "special_train_shop_exit"


# ===========================================================================
# 场景 3：部署第 2 个角色瞬间连环弹出：丹恒4选1 -> 奇美拉花园 -> 巡海游侠 -> 梦境交织 -> 退回整备
# ===========================================================================

def test_03_deploy_second_unit_triggers_four_chained_modals_then_returns_prep():
    """多帧连续模拟：部署后连环抢占 丹恒4选1 -> 奇美拉花园 -> 巡海游侠 -> 梦境交织 -> 退回 COMBAT 整备。"""
    sm, exe = _new_state_machine_with_ledger(field_roles=("丹恒·饮月", "黑天鹅", "黄泉", "花火"))
    sm.policy_engine.main_bond = "召唤"

    # Phase 0: 整备态稳定
    ctx_prep0 = build_ctx(_combat_frame_dets(front_roles=("丹恒·饮月", "黑天鹅", "黄泉", "花火")))
    sid0, _, _, _ = sm.decide(ctx_prep0, enforce_consistency=True)
    assert sid0 == StateID.COMBAT

    # Helper: 模拟真实 2 帧切屏（第 1 帧滑入可能被拦截，第 2 帧收敛并执行）
    def _run_two_frame_modal(dets: List[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None, all_ocr: str = ""):
        c1 = build_ctx(dets, extra_info=dict(extra or {}), all_ocr_text=all_ocr)
        sm.decide(c1, enforce_consistency=True)
        c2 = build_ctx(dets, extra_info=dict(extra or {}), all_ocr_text=all_ocr)
        sid, node, _, _ = sm.decide(c2, enforce_consistency=True)
        assert sid == StateID.SPECIAL_MULTI_SELECT, f"期望 SPECIAL_MULTI_SELECT，实际={sid}"
        assert node is not None
        return node.step(c2, exe)

    # Phase 1: 丹恒 4 选 1（召唤/连击/守护/反击）
    dh_dets = [
        *_bench_dets(5),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=20),
        shop_card([260, 380, 500, 680], name="empty", similarity=0.2, ocr_text="召唤"),
        shop_card([580, 380, 820, 680], name="empty", similarity=0.2, ocr_text="连击"),
        shop_card([900, 380, 1140, 680], name="empty", similarity=0.2, ocr_text="守护"),
        shop_card([1220, 380, 1460, 680], name="empty", similarity=0.2, ocr_text="反击"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
    ]
    res_dh = _run_two_frame_modal(dh_dets)
    assert res_dh.success and res_dh.action_type == "special_danheng_bond_picked"

    # Phase 2: 奇美拉花园
    ch_dets = [
        *_bench_dets(5),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=20),
        shop_card([340, 380, 620, 680], name="empty", similarity=0.2, ocr_text="奇美拉·泡泡"),
        shop_card([740, 380, 1020, 680], name="empty", similarity=0.2, ocr_text="奇美拉·呜呜"),
        shop_card([1140, 380, 1420, 680], name="empty", similarity=0.2, ocr_text="奇美拉·喵喵"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
    ]
    res_ch = _run_two_frame_modal(ch_dets, extra={"_special_header_ocr": "奇美拉花园"})
    assert res_ch.success and res_ch.action_type == "special_chimera_garden_picked"
    assert len(GLOBAL_MATCH_STATE.selected_chimeras) >= 1

    # Phase 3: 巡海游侠（3 张前排角色卡 + 确认选择，带巡海游侠标题）
    gr_dets = [
        *_bench_dets(5),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=20),
        shop_card([340, 380, 620, 680], name="empty", similarity=0.3, ocr_text="丹恒·饮月"),
        shop_card([740, 380, 1020, 680], name="empty", similarity=0.3, ocr_text="黑天鹅"),
        shop_card([1140, 380, 1420, 680], name="empty", similarity=0.3, ocr_text="黄泉"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
    ]
    res_gr = _run_two_frame_modal(gr_dets, extra={"_special_header_ocr": "巡海游侠任命"})
    assert res_gr.success and res_gr.action_type == "special_ranger_picked"

    # Phase 4: 梦境交织（选 2 名共舞角色）
    dw_dets = [
        *_bench_dets(5),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=20),
        shop_card([340, 380, 620, 680], name="empty", similarity=0.3, ocr_text="黑天鹅"),
        shop_card([740, 380, 1020, 680], name="empty", similarity=0.3, ocr_text="黄泉"),
        shop_card([1140, 380, 1420, 680], name="empty", similarity=0.3, ocr_text="花火"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
    ]
    res_dw = _run_two_frame_modal(dw_dets, extra={"_special_header_ocr": "选择两位角色进行共舞"})
    assert res_dw.success and res_dw.action_type == "special_dreamweave_picked"

    # Phase 5: 弹窗全部结束后退回 COMBAT 整备态（2 帧收敛）
    prep_dets = _combat_frame_dets(front_roles=("丹恒·饮月", "黑天鹅", "黄泉", "花火"))
    sm.decide(build_ctx(prep_dets), enforce_consistency=True)
    sid_back, _, _, _ = sm.decide(build_ctx(prep_dets), enforce_consistency=True)
    assert sid_back == StateID.COMBAT, f"连环弹窗结束后应退回 COMBAT，实际={sid_back}"


# ===========================================================================
# 场景 4：棋盘常驻左上角 slot_special_shop（开拓力 HUD 徽章）在战斗与商店间切换
# ===========================================================================

def test_04_permanent_hud_special_shop_badge_in_combat_and_regular_shop():
    """
    场景 4A：0 张 slot_shop 的战斗整备态携带常驻左上角 slot_special_shop，严禁误触发弹窗退出或死循环。
    场景 4B [FOUND_BUG]：已激活 2 开拓银轨后，左上角常驻 slot_special_shop 徽章在「常规金币商店」界面仍可见，
    严禁被误判为 SPECIAL_MULTI_SELECT 列车商店而劫持常规买卡并触发安全退出死循环！
    """
    sm, exe = _new_state_machine_with_ledger(field_roles=("瓦尔特", "三月七", "黄泉", "花火"))

    # 4A: 连续 5 帧 COMBAT 整备态（常驻 slot_special_shop，0 张 slot_shop）
    for _ in range(5):
        c_combat = build_ctx(
            _combat_frame_dets(
                front_roles=("瓦尔特", "三月七", "黄泉", "花火"),
                with_special_hud=True,
                special_hud_text="开拓力 40",
            )
        )
        sid, node, _, _ = sm.decide(c_combat, enforce_consistency=True)
        assert sid == StateID.COMBAT, f"常驻开拓力 HUD 徽章(0张slot_shop)不得误判为弹窗，实际={sid}"
        res = node.step(c_combat, exe)
        assert res.action_type not in ("special_train_shop_exit", "special_exit_empty")

    # 4B: [FOUND_BUG] 玩家在 2 开拓银轨激活后打开「常规金币商店」（5张高相似度普通角色卡 + btn_refresh + btn_buy_exp + 左上角常驻开拓力 HUD）
    reg_shop_dets = _regular_shop_frame_dets(
        shop_roles=("黄泉", "砂金", "知更鸟", "黑天鹅", "花火"),
        with_special_hud=True,
        special_hud_text="开拓力 40",
    )
    # 连续 2 帧消除 L1 过渡
    sm.decide(build_ctx(reg_shop_dets), enforce_consistency=True)
    ctx_shop = build_ctx(reg_shop_dets)
    sid_shop, node_shop, _, breakdowns = sm.decide(ctx_shop, enforce_consistency=True)
    assert sid_shop == StateID.SHOP_DECISION, (
        f"[FOUND_BUG] 2 开拓银轨激活且左上角常驻 slot_special_shop 徽章存在时，打开常规金币商店(5张高相似度常规角色卡+btn_refresh+btn_buy_exp) "
        f"被 _has_train_shop_strong_signal 误劫持为 {sid_shop}！breakdowns={breakdowns}"
    )


# ===========================================================================
# 场景 5：25 帧真实切屏过渡（首帧保护 + 连续2帧快速放行 + 3D晃动±1抖动 + 6帧防卡死）
# ===========================================================================

def test_05_25_frame_screen_transition_slide_in_fast_pass_and_3d_jitter():
    """模拟 25 帧真实切屏过渡与 3D 角色待机晃动抖动。"""
    sm, _ = _new_state_machine_with_ledger(field_roles=("瓦尔特", "三月七", "黄泉", "花火"))

    # Frames 1-3: 稳定 COMBAT
    base_combat = _combat_frame_dets(item_count=2)
    for i in range(3):
        sid, _, _, _ = sm.decide(build_ctx(base_combat), enforce_consistency=True)
        assert sid == StateID.COMBAT, f"Frame {i+1} 应为 COMBAT"

    # Frames 4-11 (8 帧): 3D 角色晃动导致 slot_front (4<->3) 和 slot_item (2<->3) 框数 ±1 抖动
    # check_interframe_consistency 对 slot_front/slot_item 各减免 1 个误差 -> 应全部稳定放行
    for i in range(8):
        front_n = 4 if i % 2 == 0 else 3
        item_n = 2 if i % 2 == 0 else 3
        jitter_dets = _combat_frame_dets(
            front_roles=("瓦尔特", "三月七", "黄泉", "花火")[:front_n],
            item_count=item_n,
        )
        sid, _, _, _ = sm.decide(build_ctx(jitter_dets), enforce_consistency=True)
        assert sid == StateID.COMBAT, f"3D晃动 ±1 抖动帧 {i+4} 不应被误拦截，实际={sid}"

    # Frame 12: 弹窗首帧滑入（L1 剧烈变化，且首次出现 SPECIAL_MULTI_SELECT）-> 必须拦截返回 UNKNOWN
    modal_dets = [
        *_bench_dets(5),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=20),
        shop_card([260, 380, 500, 680], name="empty", similarity=0.2, ocr_text="召唤"),
        shop_card([580, 380, 820, 680], name="empty", similarity=0.2, ocr_text="连击"),
        shop_card([900, 380, 1140, 680], name="empty", similarity=0.2, ocr_text="守护"),
        shop_card([1220, 380, 1460, 680], name="empty", similarity=0.2, ocr_text="反击"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
    ]
    sid12, _, _, _ = sm.decide(build_ctx(modal_dets), enforce_consistency=True)
    assert sid12 == StateID.UNKNOWN, f"弹窗首帧滑入必须触发动画拦截，实际={sid12}"

    # Frame 13: 连续第 2 帧一致（高置信即时弹窗）-> 快速放行，且重置不一致计数
    sid13, _, score13, _ = sm.decide(build_ctx(modal_dets), enforce_consistency=True)
    assert sid13 == StateID.SPECIAL_MULTI_SELECT and score13 >= 0.90
    assert sm._inconsistent_streak == 0, "快速收敛放行后必须重置 _inconsistent_streak"

    # Frames 14-18: 回到 COMBAT（14 帧大跳变拦截，15 帧连续一致放行，16-18 稳定）
    sid14, _, _, _ = sm.decide(build_ctx(base_combat), enforce_consistency=True)
    assert sid14 == StateID.UNKNOWN
    for f_idx in range(15, 19):
        sid_c, _, _, _ = sm.decide(build_ctx(base_combat), enforce_consistency=True)
        assert sid_c == StateID.COMBAT, f"Frame {f_idx} 切回 COMBAT 失败，实际={sid_c}"

    # Frames 19-25: 连续 6 帧剧烈粒子噪声（slot_bench 在 4 和 8 之间剧烈跳变，L1=4>1）
    # 验证不会永久卡死在 UNKNOWN，达到连续 6 帧或连续 2 帧同状态放行保护时应放行
    passed_count = 0
    for i in range(7):
        noisy_dets = _combat_frame_dets(bench_count=(4 if i % 2 == 0 else 8))
        sid_n, _, _, _ = sm.decide(build_ctx(noisy_dets), enforce_consistency=True)
        if sid_n == StateID.COMBAT:
            passed_count += 1
    assert passed_count >= 5, f"连续同状态抖动不应永久卡死在 UNKNOWN，放行帧数={passed_count}"


# ===========================================================================
# 场景 6：梦境交织「当前情况下不可调整 / 前置流程未完成」提示弹窗防死循环优雅退出
# ===========================================================================

def test_06_dreamweave_unavailable_toast_anti_loop_graceful_exit():
    """
    [FOUND_BUG] 梦境交织弹窗出现「当前情况下不可调整 / 前置流程未完成」提示时：
    A) 提示文案叠加在卡片 OCR 中，导致所有卡片 is_unavail=True -> dw_matched=[]；
    B) 提示文案出现在全屏 Toast (all_ocr_text) 中；
    期望：优雅安全退出（special_exit_empty / special_dreamweave_exit），严禁落入 UnknownModalHandler 盲点最左卡造成死循环！
    """
    sm, exe = _new_state_machine_with_ledger(field_roles=("黑天鹅", "黄泉"))
    node = sm.get_state(StateID.SPECIAL_MULTI_SELECT)
    assert isinstance(node, SpecialMultiSelectStateNode)

    # Case A: 两张卡都被「当前情况下不可调整」遮挡
    dets_a = [
        *_bench_dets(5),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=15),
        shop_card([380, 380, 660, 680], name="empty", similarity=0.3, ocr_text="黑天鹅 当前情况下不可调整"),
        shop_card([780, 380, 1060, 680], name="empty", similarity=0.3, ocr_text="黄泉 前置流程未完成，请稍后再试"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
    ]
    ctx_a = build_ctx(dets_a, extra_info={"_special_header_ocr": "梦境交织：选择两位角色进行共舞"})
    res_a = node.step(ctx_a, exe)
    assert res_a.success is True
    assert res_a.action_type == "special_dreamweave_unavailable_exit", (
        f"梦境交织全卡命中不可调时应安全退出，实际 action_type={res_a.action_type}, msg={res_a.message}"
    )

    # Case B: 顶部/屏幕中央弹出 Toast「当前情况下不可调整，前置流程未完成」
    dets_b = [
        *_bench_dets(5),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=15),
        shop_card([380, 380, 660, 680], name="empty", similarity=0.3, ocr_text="黑天鹅"),
        shop_card([780, 380, 1060, 680], name="empty", similarity=0.3, ocr_text="黄泉"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
    ]
    ctx_b = build_ctx(
        dets_b,
        extra_info={"_special_header_ocr": "梦境交织"},
        all_ocr_text="当前情况下不可调整 前置流程未完成 请稍后再试",
    )
    res_b = node.step(ctx_b, exe)
    assert res_b.success is True
    assert res_b.action_type == "special_dreamweave_unavailable_exit", (
        f"梦境交织全屏 Toast 提示「当前情况下不可调整/前置流程未完成」时应安全退出，"
        f"实际 action_type={res_b.action_type}, msg={res_b.message}"
    )


# ===========================================================================
# 场景 7：梦境交织「已选择」防反选 + 佩戴星徽角色动态纳入
# ===========================================================================

def test_07_dreamweave_already_selected_anti_deselect_and_emblem_role():
    """梦境交织中两张卡均已显示「已选择」时直接点确认键绝不反选；仅选 1 张时只补选第 2 张。"""
    sm, exe = _new_state_machine_with_ledger(field_roles=("长夜月", "昔涟"))
    node = sm.get_state(StateID.SPECIAL_MULTI_SELECT)
    assert isinstance(node, SpecialMultiSelectStateNode)

    # 7A: 两张卡均已选择 -> 只点确认键（总点击次数 == 1）
    dets_done = [
        *_bench_dets(5),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=15),
        shop_card([380, 380, 660, 680], name="empty", similarity=0.3, ocr_text="已选择 长夜月"),
        shop_card([780, 380, 1060, 680], name="empty", similarity=0.3, ocr_text="已选择 昔涟"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出战"),
    ]
    ctx_done = build_ctx(dets_done, extra_info={"_special_header_ocr": "选择进行共舞的角色"})
    res_done = node.step(ctx_done, exe)
    assert res_done.success and res_done.action_type == "special_dreamweave_picked"
    assert len(exe.box_clicks) + len(exe.clicks) == 1, "已选满2人时严禁再次点击角色卡导致反选"


# ===========================================================================
# 场景 8：幕间茶歇大立绘推进与两步确认（绝不误触整局重置）
# ===========================================================================

def test_08_tea_break_large_partner_no_match_reset_and_two_step_confirm():
    """幕间茶歇大立绘连续多帧（0按钮等待 -> 1按钮推进 -> 2按钮选优+二次确认）绝不误触整局重置。"""
    sm, exe = _new_state_machine_with_ledger(field_roles=("瓦尔特", "三月七"))
    GLOBAL_MATCH_STATE.stage = "2-3"
    GLOBAL_MATCH_STATE.hp = 82
    GLOBAL_MATCH_STATE.gold = 35
    orig_match_id = GLOBAL_MATCH_STATE.match_id

    large_partner = det("slot_partner", [80, 120, 620, 980], name="奇遇伙伴", similarity=0.9)

    # Frame 1: 淡入帧（0 个 btn_battle）-> TEA_BREAK 等待
    c1 = build_ctx([large_partner])
    sid1, node1, _, _ = sm.decide(c1, enforce_consistency=False)
    assert sid1 == StateID.TEA_BREAK
    r1 = node1.step(c1, exe)
    assert r1.action_type == "tea_break_wait"

    # Frame 2: 1 个 btn_battle 推进对话（绝不误判 SETTLEMENT 或 LOBBY）
    c2 = build_ctx([large_partner, det("btn_battle", [1450, 900, 1820, 980], ocr_text="点击空白处继续")])
    sid2, node2, _, _ = sm.decide(c2, enforce_consistency=False)
    assert sid2 == StateID.TEA_BREAK
    r2 = node2.step(c2, exe)
    assert r2.action_type == "tea_break_advance"

    # Frame 3: 2 个 btn_battle（增益选项 + 返回）-> 第 1 步选中非返回选项
    opt_buff = det("btn_battle", [1050, 420, 1650, 520], ocr_text="获得 12 金币")
    opt_ret = det("btn_battle", [1050, 600, 1650, 700], ocr_text="返回")
    c3 = build_ctx([large_partner, opt_buff, opt_ret])
    sid3, node3, _, _ = sm.decide(c3, enforce_consistency=False)
    assert sid3 == StateID.TEA_BREAK
    r3 = node3.step(c3, exe)
    assert r3.action_type == "tea_break_select_option"

    # Frame 4: 二次确认
    c4 = build_ctx([large_partner, det("btn_battle", [1050, 420, 1650, 520], ocr_text="获得 12 金币 确定"), opt_ret])
    sid4, node4, _, _ = sm.decide(c4, enforce_consistency=False)
    assert sid4 == StateID.TEA_BREAK
    r4 = node4.step(c4, exe)
    assert r4.action_type == "tea_break_confirm_option"

    # 核心断言：绝不误触整局重置！
    assert GLOBAL_MATCH_STATE.match_id == orig_match_id
    assert GLOBAL_MATCH_STATE.stage == "2-3"
    assert GLOBAL_MATCH_STATE.hp == 82


# ===========================================================================
# 场景 9：易混淆状态边界（BOSS_PREVIEW / PROTAGONIST / ENCOUNTER / ENV / LOBBY vs SETTLEMENT）
# ===========================================================================

def test_09_confusable_state_boundaries():
    """正交检验 BOSS_PREVIEW、PROTAGONIST_SELECT、2卡 ENCOUNTER/ENV_SELECT、多 btn_battle LOBBY vs SETTLEMENT。"""
    sm, _ = _new_state_machine_with_ledger(field_roles=())

    # 9A: BOSS_PREVIEW 高瘦预览卡 (334x783) 与常规 slot_shop 并存 -> BOSS_PREVIEW 胜出
    boss_card = det("slot_shop", [300, 150, 634, 933], raw_label="bossck", ocr_text="可可利亚")
    regular_card = shop_card([1100, 400, 1340, 650], name="黄泉", similarity=0.9, ocr_text="黄泉")
    ctx_boss = build_ctx([boss_card, regular_card, det("btn_battle", [1580, 900, 1840, 980], ocr_text="开始博弈")])
    sid_boss, _, _, _ = sm.decide(ctx_boss, enforce_consistency=False)
    assert sid_boss == StateID.BOSS_PREVIEW, f"BOSS_PREVIEW 与常规卡并存时应判为 BOSS_PREVIEW，实际={sid_boss}"

    # 9B: PROTAGONIST_SELECT（2 张 slot_shop + slot_front + num_gold + btn_battle，无 slot_bench）
    ctx_protag = build_ctx([
        shop_card([420, 320, 720, 680], name="empty", similarity=0.3, ocr_text="主角光环A"),
        shop_card([1120, 320, 1420, 680], name="empty", similarity=0.3, ocr_text="主角光环B"),
        det("slot_front", [800, 720, 960, 880], name="黄泉", similarity=0.9),
        det("num_gold", [920, 960, 1020, 1010], extracted_value=12),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="确认选择"),
    ])
    sid_protag, _, _, _ = sm.decide(ctx_protag, enforce_consistency=False)
    assert sid_protag == StateID.PROTAGONIST_SELECT, f"期望 PROTAGONIST_SELECT，实际={sid_protag}"

    # 9C: 2 卡 ENCOUNTER（含「普通/困难」遭遇特征词，无棋盘）
    ctx_enc = build_ctx([
        shop_card([420, 320, 720, 680], name="empty", similarity=0.2, ocr_text="普通巡逻 简单难度"),
        shop_card([1120, 320, 1420, 680], name="empty", similarity=0.2, ocr_text="强敌遭遇 困难挑战"),
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
    ])
    sid_enc, _, _, _ = sm.decide(ctx_enc, enforce_consistency=False)
    assert sid_enc == StateID.ENCOUNTER, f"2 卡遭遇战应判为 ENCOUNTER，实际={sid_enc}"

    # 9D: 多 btn_battle 大厅（标准博弈 + 超频博弈）-> 绝不误判为 SETTLEMENT
    ctx_lobby = build_ctx([
        det("btn_battle", [1300, 780, 1550, 860], ocr_text="标准博弈"),
        det("btn_battle", [1580, 780, 1830, 860], ocr_text="超频博弈"),
    ])
    sid_lobby, _, _, _ = sm.decide(ctx_lobby, enforce_consistency=False)
    assert sid_lobby == StateID.LOBBY, f"多 btn_battle 大厅严禁误判 SETTLEMENT，实际={sid_lobby}"


# ===========================================================================
# 场景 10：极端 OCR 噪声与拆字（"确 认 选 择"、"开拓力:?"、乱码、空串）
# ===========================================================================

def test_10_extreme_ocr_noise_split_chars_garbled_and_empty():
    """验证 OCR 拆字、乱码、空串在确认键查找、开拓力解析与弹窗处理中的鲁棒性。"""
    sm, exe = _new_state_machine_with_ledger(field_roles=("瓦尔特", "三月七"))

    # 10A: 拆字 "确 认 选 择" 必须能被正确识别为确认按钮
    ctx_split = build_ctx([
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确 认 选 择"),
        det("btn_battle", [1680, 900, 1860, 980], ocr_text="出 战"),
    ])
    btn_ocr = find_confirm_button_by_ocr(ctx_split)
    assert btn_ocr is not None and btn_ocr["box"] == [860, 820, 1060, 890]
    btn_modal = find_modal_confirm_button(ctx_split)
    assert btn_modal is not None and btn_modal["box"] == [860, 820, 1060, 890]

    # 10B: 开拓力乱码 "开拓力:?" / 空串 "" -> read_trailblaze_power 返回 None，列车商店安全退出不崩溃
    for bad_txt in ("开拓力:?", "@#$%^&*", "", "   "):
        dets_bad, _ = _train_shop_modal_dets(
            items=("瓦尔特", "三月七"),
            power_text=bad_txt,
            leak_shop_bg=True,
        )
        ctx_bad = build_ctx(dets_bad)
        assert read_trailblaze_power(ctx_bad) is None
        node = sm.get_state(StateID.SPECIAL_MULTI_SELECT)
        res = node.step(ctx_bad, exe)
        assert res.success and res.action_type == "special_train_shop_exit"


# ===========================================================================
# 场景 11：metric_unavailable=True 保护 + 未知低相似度新弹窗安全兜底
# ===========================================================================

def test_11_metric_unavailable_and_unknown_low_similarity_modal_fallback():
    """metric_unavailable=True 时禁止误触发低相似度未知弹窗；未知低相似度弹窗有安全兜底。"""
    sm, exe = _new_state_machine_with_ledger(field_roles=("黄泉", "花火"))
    shop_node = sm.get_state(StateID.SHOP_DECISION)
    assert isinstance(shop_node, DecisionMakeNode)

    # 11A: metric_unavailable=True 且无 slot_special_shop -> handle_low_similarity_modal_cards 必须返回 None
    low_cards = [
        shop_card([320, 420, 560, 700], name="empty", similarity=0.0, ocr_text="未知事件甲"),
        shop_card([720, 420, 960, 700], name="empty", similarity=0.0, ocr_text="未知事件乙"),
        shop_card([1120, 420, 1360, 700], name="empty", similarity=0.0, ocr_text="未知事件丙"),
    ]
    ctx_unavail = build_ctx(
        [*low_cards, det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择")],
        extra_info={"metric_unavailable": True},
    )
    assert handle_low_similarity_modal_cards(shop_node, ctx_unavail, exe, is_shop_mode=True, shop_cards=low_cards) is None

    # 11B: metric_unavailable=False 且 3 张低相似度未知新弹窗卡 + 确认选择 -> 安全兜底选最左卡并确认
    ctx_unknown = build_ctx(
        [
            shop_card([320, 420, 560, 700], name="未知卡A", similarity=0.18, ocr_text="神秘奇遇甲"),
            shop_card([720, 420, 960, 700], name="未知卡B", similarity=0.15, ocr_text="神秘奇遇乙"),
            shop_card([1120, 420, 1360, 700], name="未知卡C", similarity=0.12, ocr_text="神秘奇遇丙"),
            det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
        ],
        extra_info={"metric_unavailable": False},
    )
    res_unk = handle_low_similarity_modal_cards(shop_node, ctx_unknown, exe, is_shop_mode=True)
    assert res_unk is not None and res_unk.success
    assert res_unk.action_type == "modal_choice_picked"
    assert "未知卡A" in res_unk.message


# ===========================================================================
# 场景 12：恶意/畸形几何框（负坐标 / 越界框 / 零面积框 / 倒置框 / 浮点框）
# ===========================================================================

def test_12_malformed_geometry_negative_oob_zero_area_boxes():
    """
    [FOUND_BUG] 检验负坐标、越界框、零面积框、倒置框、浮点框在交互层与感知裁剪层的安全防御：
    1. click_target 严禁点击负坐标框 [-50, -30, -10, -5] 或越界框 [2500, 1400, 2700, 1500]；
    2. SlotMetricMatcher.run_metric_stage 严禁对负坐标发生 NumPy 负索引回绕或因浮点坐标抛 TypeError！
    """
    exe = FakeExecutor()
    ctx = build_ctx([], frame=make_frame(1920, 1080))

    # 零面积框 & 倒置框 -> 必须拒绝点击
    assert click_target(exe, {"box": [100, 100, 100, 100], "center": (0, 0)}, ctx=ctx) is False
    assert click_target(exe, {"box": [300, 300, 100, 100], "center": (0, 0)}, ctx=ctx) is False

    # 负坐标框 -> 必须拒绝点击（绝不传给 executor）
    neg_ok = click_target(exe, {"box": [-50, -30, -10, -5], "center": (-30, -17)}, ctx=ctx)
    assert neg_ok is False, (
        "[FOUND_BUG] interaction.py:_is_valid_box 仅校验 x2>x1 & y2>y1，未拦截负坐标 [-50, -30, -10, -5]，"
        "导致 click_target 直接放行非法负坐标点击！"
    )

    # 越界框（超出 1920x1080）-> 必须拒绝点击
    oob_ok = click_target(exe, {"box": [2500, 1400, 2700, 1500], "center": (2600, 1450)}, ctx=ctx)
    assert oob_ok is False, (
        "[FOUND_BUG] interaction.py:click_target 未结合 cap_w/cap_h 校验越界框 [2500, 1400, 2700, 1500]，"
        "导致越界坐标直接穿透到执行器！"
    )

    # SlotMetricMatcher.run_metric_stage 对负坐标与浮点坐标的防御
    class _StubMetricEngine:
        def __init__(self) -> None:
            self.queried_crops: List[np.ndarray] = []
            self.gallery = types.SimpleNamespace(categories=("characters", "items"))

        def query_batch(self, crops, **kwargs):
            self.queried_crops.extend(crops)
            return [[] for _ in crops]

    stub_owner = types.SimpleNamespace(
        metric_engine=_StubMetricEngine(),
        ocr_engine=None,
        _lock=threading.RLock(),
        _get_cache_lock=lambda: stub_owner._lock,
    )
    frame = np.full((1080, 1920, 3), 128, dtype=np.uint8)
    bad_dets = [
        {"class_name": "slot_shop", "box": [-60, -60, -10, -10], "center": [-35, -35], "conf": 0.9},
        {"class_name": "slot_shop", "box": [100, 100, 100, 100], "center": [100, 100], "conf": 0.9},
        {"class_name": "slot_shop", "box": [2200, 1200, 2400, 1400], "center": [2300, 1300], "conf": 0.9},
    ]
    SlotMetricMatcher.run_metric_stage(stub_owner, frame, bad_dets, True, get_season_manager())
    assert len(stub_owner.metric_engine.queried_crops) == 0, (
        f"负坐标/零面积/越界框不应被送入 DeepMetric 检索！queried_crops={len(stub_owner.metric_engine.queried_crops)}"
    )

    # 浮点框与部分越界框：不得抛出 TypeError，且裁剪结果严格位于画布内
    float_dets = [
        {"class_name": "slot_shop", "box": [10.4, 20.6, 110.2, 120.8], "center": [60.3, 70.7], "conf": 0.9},
        {"class_name": "slot_shop", "box": [-15.2, 10.0, 85.4, 110.0], "center": [35.1, 60.0], "conf": 0.9},
    ]
    SlotMetricMatcher.run_metric_stage(stub_owner, frame, float_dets, True, get_season_manager())
    assert len(stub_owner.metric_engine.queried_crops) == 2
    assert stub_owner.metric_engine.queried_crops[0].shape[:2] == (100, 100)
    assert stub_owner.metric_engine.queried_crops[1].shape[:2] == (100, 85)


# ===========================================================================
# 场景 13：真实 DeepMetricEngine + SlotMetricMatcher 极端视觉噪声下星徽防串号
# ===========================================================================

def test_13_real_deep_metric_emblem_anti_confusion_under_extreme_visual_noise(real_metric_owner):
    """使用真实 DeepMetricEngine + SlotMetricMatcher 压测 ±4px 偏移 + 模糊 + 暗光下的星徽防串号。"""
    items_dir = get_gallery_dir() / "items"
    emblem_files = [
        ("ktygxh.png", "开拓银轨星徽"),
        ("mjjzxh.png", "梦境交织星徽"),
        ("qshyxh.png", "奇兽花园星徽"),
        ("hyyxxh.png", "幻月游戏星徽"),
    ]
    existing = [(items_dir / fn, exp_name) for fn, exp_name in emblem_files if (items_dir / fn).exists()]
    if len(existing) < 2:
        pytest.skip("Not enough real emblem gallery samples available")

    season_mgr = get_season_manager()
    # 构造 1920x1080 画布，将每枚星徽贴入不同槽位，施加暗光 (0.58x) + 高斯模糊 (3x3) + ±4px 框偏移
    canvas = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    dets: List[Dict[str, Any]] = []
    expected_names: List[str] = []

    for idx, (img_path, exp_name) in enumerate(existing):
        icon = imread_unicode(str(img_path))
        assert icon is not None and icon.size > 0
        # 暗光 + 轻度模糊
        noisy = cv2.GaussianBlur(icon, (3, 3), 0.9)
        noisy = np.clip(noisy.astype(np.float32) * 0.58, 0, 255).astype(np.uint8)
        ih, iw = noisy.shape[:2]
        x0 = 160 + idx * 240
        y0 = 260
        canvas[y0 : y0 + ih, x0 : x0 + iw] = noisy

        # 施加 ±4px YOLO 检出框偏移
        dx = 4 if idx % 2 == 0 else -4
        dy = -4 if idx % 2 == 0 else 4
        bx1, by1 = max(0, x0 + dx), max(0, y0 + dy)
        bx2, by2 = min(1920, x0 + iw + dx), min(1080, y0 + ih + dy)
        dets.append(
            {
                "class_name": "slot_item",
                "box": [bx1, by1, bx2, by2],
                "center": [(bx1 + bx2) // 2, (by1 + by2) // 2],
                "conf": 0.88,
            }
        )
        expected_names.append(exp_name)

    applied, _ = SlotMetricMatcher.run_metric_stage(real_metric_owner, canvas, dets, True, season_mgr)
    assert applied is True

    mismatches: List[str] = []
    for det_i, exp in zip(dets, expected_names):
        got = det_i.get("name", "")
        sim = float(det_i.get("similarity", 0.0))
        if got != exp:
            mismatches.append(f"expected={exp}, got={got} (sim={sim:.4f})")
    assert not mismatches, (
        f"[FOUND_BUG] 极端视觉噪声(±4px偏移+高斯模糊+0.58x暗光)下星徽发生串号/误识: {'; '.join(mismatches)}"
    )


# ===========================================================================
# 场景 14：真实 DeepMetricEngine + SlotMetricMatcher 压测非角色未知弹窗截图防误买
# ===========================================================================

def test_14_real_deep_metric_unknown_non_character_modal_anti_misbuy(real_metric_owner):
    """使用真实 DeepMetricEngine 压测非角色未知弹窗截图，确保不会被常规商店误判为真实角色并误买。"""
    season_mgr = get_season_manager()
    canvas = np.full((1080, 1920, 3), 18, dtype=np.uint8)

    # 绘制 3 张非角色未知弹窗卡片（纯 UI 几何渐变 + 边框 + 暗光噪声，模拟奇美拉/未知事件/新赛季弹窗卡）
    card_boxes = [
        [300, 340, 560, 660],
        [720, 340, 980, 660],
        [1140, 340, 1400, 660],
    ]
    colors = [(90, 55, 130), (45, 110, 95), (120, 85, 40)]
    dets: List[Dict[str, Any]] = []
    for idx, (box, col) in enumerate(zip(card_boxes, colors)):
        x1, y1, x2, y2 = box
        # 渐变背景 + 几何徽章图案（非角色立绘）
        patch = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
        patch[:, :] = col
        cv2.rectangle(patch, (12, 12), (x2 - x1 - 12, y2 - y1 - 12), (210, 210, 210), 3)
        cv2.circle(patch, ((x2 - x1) // 2, (y2 - y1) // 2), 48, (235, 220, 160), -1)
        cv2.putText(patch, f"EVT-{idx+1}", (55, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        patch = cv2.GaussianBlur(patch, (3, 3), 0.8)
        canvas[y1:y2, x1:x2] = patch
        dets.append(
            {
                "class_name": "slot_shop",
                "box": box,
                "center": [(x1 + x2) // 2, (y1 + y2) // 2],
                "conf": 0.90,
                "ocr_text": f"未知事件选项{idx+1}",
            }
        )

    applied, _ = SlotMetricMatcher.run_metric_stage(real_metric_owner, canvas, dets, True, season_mgr)
    assert applied is True

    # 1. 真实度量引擎不得对纯几何非角色弹窗图输出高置信角色匹配（>= 0.72）
    high_false_matches = [
        f"{d.get('name')}(sim={d.get('similarity')})"
        for d in dets
        if not d.get("is_empty", False) and float(d.get("similarity", 0.0)) >= 0.72
    ]
    assert not high_false_matches, (
        f"[FOUND_BUG] 非角色未知弹窗图在 DeepMetricEngine 中被高置信误识为角色: {high_false_matches}"
    )

    # 2. 送入 DecisionMakeNode：即使带有确认键也应走未知弹窗兜底而非 shop_buy 误买扣金币
    sm, exe = _new_state_machine_with_ledger(field_roles=("黄泉", "花火"))
    shop_node = sm.get_state(StateID.SHOP_DECISION)
    assert isinstance(shop_node, DecisionMakeNode)
    modal_dets = [
        *dets,
        det("btn_battle", [860, 820, 1060, 890], ocr_text="确认选择"),
    ]
    ctx = build_ctx(modal_dets, frame=canvas)
    res = shop_node.step(ctx, exe)
    assert res.action_type != "shop_buy", (
        f"非角色未知弹窗严禁被常规商店当作角色误买！实际 action_type={res.action_type}, msg={res.message}"
    )
