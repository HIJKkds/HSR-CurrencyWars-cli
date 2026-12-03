# -*- coding: utf-8 -*-
"""
回归测试：2026-12-03 实机 3 项关键修复验证
1. 幕间茶歇 (TEA_BREAK)：
   - 画面已有独立「确认/确定」按钮时直接点击确认，绝不当成 Step 1 选项重选；
   - YOLO 漏框确认键但整帧 OCR token 含「确定/确认」时精准点击 token 坐标；
   - 右侧 0.85 兜底确认未生效时，自动阶梯升级至最右侧 (0.91) -> 右下确认锚点，绝不退回重选选项死循环。
2. 特殊多选弹窗与「选择主角」并存：
   - `find_modal_confirm_button` 严格排除「选择主角/主角选择」，即使「选择主角」排在 detections 前面也绝不误点；
   - YOLO 仅框出「选择主角」而漏框「确认选择」白框时，自动从整帧 OCR token 定位「确认选择」；
   - 首领备战阶段 (1-9) 特殊多选与「选择主角」并存时，PROTAGONIST_SELECT 得分为 0，不抢占 SPECIAL_MULTI_SELECT。
3. 锁定本局唯一主 C 后，主羁绊严格从该主 C 身上的有效主攻羁绊中择优：
   - 锁定主 C 为「景元」（有效主攻羁绊仅「召唤」）时，即使场上/备战席堆满「欢愉」角色，主羁绊也绝不漂移为「欢愉」；
   - 锁定主 C 为「那刻夏」（有效主攻羁绊「奇兽花园」「连击」）时，只在二者间按棋盘权重择优，绝不漂移到无关羁绊；
   - `LineupModelScorer.suggest_dual_bonds` 与 `derive_main_bond` 口径完全一致。
"""
from __future__ import annotations

from typing import Any, List, Tuple

from core.decision.board_ledger import FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.lineup_model_scorer import LineupModelScorer
from core.ml.schema import GuideLineupRecord, StageLineupSnapshot, StageRoleUnit
from core.state_machine import (
    MultiModalScorer,
    PerceptionContext,
    StateID,
    TeaBreakStateNode,
)
from core.state_machine.nodes.modals.base import find_modal_confirm_button


class _FakeExecutor:
    def __init__(self) -> None:
        self.clicks: List[Tuple[int, int]] = []

    def click(self, x: int, y: int, **kwargs: Any) -> None:
        self.clicks.append((int(x), int(y)))


def _large_partner() -> dict[str, Any]:
    return {
        "class_name": "slot_partner",
        "box": [120, 220, 600, 840],
        "center": (360, 530),
        "conf": 0.94,
    }


def _btn(box: List[int], ocr_text: str = "", cls: str = "btn_battle") -> dict[str, Any]:
    return {
        "class_name": cls,
        "box": box,
        "center": ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2),
        "conf": 0.92,
        "ocr_text": ocr_text,
    }


# ---------------------------------------------------------------------------
# 1. 幕间茶歇确认修复
# ---------------------------------------------------------------------------
def test_tea_break_standalone_confirm_button_not_reselected_as_option() -> None:
    node = TeaBreakStateNode()
    exe = _FakeExecutor()

    ctx = PerceptionContext(
        detections=[
            _large_partner(),
            _btn([1020, 420, 1680, 520], "高频刷新委托内容：刷新商店30次"),
            _btn([1500, 920, 1740, 1000], "确认"),
            _btn([1020, 720, 1680, 800], "返回"),
        ],
        resolution=(1920, 1080),
    )
    res = node.step(ctx, exe)
    assert res.success is True
    assert res.action_type == "tea_break_confirm_option"
    assert exe.clicks[-1] == (1620, 960)
    assert node._pending_option is None


def test_tea_break_confirm_via_ocr_token_and_escalation_ladder() -> None:
    node = TeaBreakStateNode()
    exe = _FakeExecutor()

    opt_box = [1000, 400, 1600, 520]
    ret_box = [1000, 680, 1600, 780]

    # Frame 1: 选中选项
    ctx_f1 = PerceptionContext(
        detections=[_large_partner(), _btn(opt_box, "高频刷新委托"), _btn(ret_box, "返回")],
        resolution=(1920, 1080),
    )
    r1 = node.step(ctx_f1, exe)
    assert r1.action_type == "tea_break_select_option"
    assert exe.clicks[-1] == (1300, 460)

    # Frame 2: YOLO 未单独框出确认键，但整帧 OCR token 精准检出右下角「确定」
    ctx_f2_tok = PerceptionContext(
        detections=[_large_partner(), _btn(opt_box, "高频刷新委托"), _btn(ret_box, "返回")],
        ocr_tokens=[{"text": "确定", "box": [1560, 930, 1700, 990], "center": (1630, 960)}],
        resolution=(1920, 1080),
    )
    r2 = node.step(ctx_f2_tok, exe)
    assert r2.action_type == "tea_break_confirm_option"
    assert exe.clicks[-1] == (1630, 960)

    # 重置验证阶梯兜底：无 OCR 确认词且连续停在同一界面时，
    # 依次点击 0.85*w -> 0.91*w 偏下 -> 确认固定锚点 (0.845, 0.905)，绝不退回重选选项中心 (1300, 460)
    node.reset_runtime_state()
    exe.clicks.clear()
    assert node.step(ctx_f1, exe).action_type == "tea_break_select_option"
    assert exe.clicks[-1] == (1300, 460)

    assert node.step(ctx_f1, exe).action_type == "tea_break_confirm_option"
    assert exe.clicks[-1] == (1510, 460)  # 1000 + 600*0.85

    assert node.step(ctx_f1, exe).action_type == "tea_break_confirm_option"
    assert exe.clicks[-1][0] >= 1540  # 1000 + 600*0.91 = 1546

    assert node.step(ctx_f1, exe).action_type == "tea_break_confirm_option"
    assert exe.clicks[-1] == (int(round(1920 * 0.845)), int(round(1080 * 0.905)))


# ---------------------------------------------------------------------------
# 2. 特殊多选弹窗与「选择主角」并存时的确认按钮定位与状态判别
# ---------------------------------------------------------------------------
def test_special_modal_confirm_ignores_select_protagonist_button() -> None:
    # 复现 2026-12-03 16:15:57 实机场景：「选择主角」排在「确认选择」之前
    protag_btn = _btn([1650, 720, 1910, 810], "选择主角", cls="btn_battle")
    modal_confirm = _btn([1300, 585, 1680, 645], "确认选择", cls="btn_battle")
    cards = [
        {"class_name": "slot_shop", "box": [560, 200, 1020, 440], "center": (790, 320), "ocr_text": "炫酷墨镜LV.1"},
        {"class_name": "slot_shop", "box": [1080, 200, 1540, 440], "center": (1310, 320), "ocr_text": "数据拷贝仪LV.1"},
    ]
    ctx = PerceptionContext(
        detections=cards + [protag_btn, modal_confirm],
        resolution=(1920, 1080),
    )
    picked = find_modal_confirm_button(ctx)
    assert picked is modal_confirm

    # 极端场景：YOLO 漏检「确认选择」白框（仅框到「选择主角」），但整帧 OCR token 有「确认选择」
    ctx_missed_box = PerceptionContext(
        detections=cards + [protag_btn],
        ocr_tokens=[
            {"text": "选择主角", "box": [1650, 720, 1910, 810], "center": (1780, 765)},
            {"text": "确认选择", "box": [1300, 585, 1680, 645], "center": (1490, 615)},
        ],
        resolution=(1920, 1080),
    )
    picked_tok = find_modal_confirm_button(ctx_missed_box)
    assert picked_tok is not None
    assert picked_tok["center"] == (1490, 615)
    assert picked_tok["ocr_text"] == "确认选择"


def test_scorer_does_not_misclassify_modal_with_select_protagonist_as_protagonist_select() -> None:
    dets = [
        {"class_name": "slot_shop", "box": [560, 200, 1020, 440], "center": (790, 320), "ocr_text": "炫酷墨镜LV.1"},
        {"class_name": "slot_shop", "box": [1080, 200, 1540, 440], "center": (1310, 320), "ocr_text": "数据拷贝仪LV.1"},
        {"class_name": "slot_front", "box": [540, 610, 650, 740], "center": (595, 675), "name": "刻律德菈"},
        {"class_name": "num_gold", "box": [1550, 860, 1700, 960], "center": (1625, 910), "ocr_text": "84"},
        _btn([1650, 720, 1910, 810], "选择主角", cls="btn_battle"),
        _btn([1300, 585, 1680, 645], "确认选择", cls="btn_battle"),
    ]
    ctx = PerceptionContext(
        detections=dets,
        resolution=(1920, 1080),
        extra_info={"stage": "1-9", "stage_code": "1-9"},
    )
    assert float(MultiModalScorer.evaluate_state(StateID.PROTAGONIST_SELECT, ctx)) == 0.0
    assert float(MultiModalScorer.evaluate_state(StateID.SPECIAL_MULTI_SELECT, ctx)) >= 0.95


# ---------------------------------------------------------------------------
# 3. 锁定本局主 C 后，主羁绊严格取自主 C 身上的有效主攻羁绊
# ---------------------------------------------------------------------------
def test_derive_main_bond_constrained_to_locked_primary_carry_bonds() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.lineup_model_scorer = None
    pe.main_bond = "欢愉"
    # 锁定本局主 C = 景元（有效主攻羁绊仅「召唤」）
    pe.lineup_commitment.state.locked_guide_id = "g_jy"
    pe.lineup_commitment.state.locked_primary_carry = "景元"
    pe.lineup_commitment.state.locked_main_bond = "欢愉"  # 模拟历史误锁定分裂态

    field = [
        FieldSlotState(slot_id=1, role_name="景元", is_occupied=True, center=(400, 440), row="前排"),
        FieldSlotState(slot_id=2, role_name="银狼LV.999", is_occupied=True, center=(500, 440), row="前排"),
        FieldSlotState(slot_id=3, role_name="火花", is_occupied=True, center=(600, 440), row="前排"),
        FieldSlotState(slot_id=4, role_name="爻光", is_occupied=True, center=(700, 440), row="后排"),
    ]
    chosen = pe.derive_main_bond(field, [])
    assert chosen == "召唤"
    assert pe.main_bond == "召唤"
    assert pe.lineup_commitment.get_locked_main_bond() == "召唤"

    # 多主攻羁绊主 C（那刻夏：奇兽花园 / 连击）：仅在二者间按棋盘权重择优，绝不漂移到欢愉
    pe.lineup_commitment.state.locked_primary_carry = "那刻夏"
    pe.lineup_commitment.state.locked_main_bond = ""
    pe.main_bond = "欢愉"
    field_nkx = [
        FieldSlotState(slot_id=1, role_name="那刻夏", is_occupied=True, center=(400, 440), row="前排"),
        FieldSlotState(slot_id=2, role_name="刻律德菈", is_occupied=True, center=(500, 440), row="后排"),  # 连击
        FieldSlotState(slot_id=3, role_name="银狼LV.999", is_occupied=True, center=(600, 440), row="前排"),  # 欢愉
        FieldSlotState(slot_id=4, role_name="火花", is_occupied=True, center=(700, 440), row="前排"),  # 欢愉
        FieldSlotState(slot_id=5, role_name="爻光", is_occupied=True, center=(800, 440), row="后排"),  # 欢愉
    ]
    chosen_nkx = pe.derive_main_bond(field_nkx, [])
    assert chosen_nkx == "连击"
    assert pe.main_bond == "连击"


def test_suggest_dual_bonds_aligns_main_bond_with_locked_primary_carry() -> None:
    pe = CurrencyWarPolicyEngine()
    joy_guide = GuideLineupRecord(
        post_id="g_joy",
        title="欢愉银狼",
        main_bond="欢愉",
        support_bond="千星商会",
        roles=["银狼LV.999", "火花", "爻光", "花火"],
        main_carries=["银狼LV.999"],
        final_stage=StageLineupSnapshot(
            stage="Final",
            front_roles=[StageRoleUnit(name="银狼LV.999", row="front", is_carry=True)],
            back_roles=[StageRoleUnit(name="火花", row="back"), StageRoleUnit(name="爻光", row="back")],
            active_bonds={"欢愉": 3},
        ),
        quality_weight=5.0,
        bookmarks=9000,
    )
    summon_guide = GuideLineupRecord(
        post_id="g_jy_summon",
        title="召唤景元",
        main_bond="召唤",
        support_bond="云上五骁",
        roles=["景元", "星期日", "风堇", "遐蝶"],
        main_carries=["景元"],
        final_stage=StageLineupSnapshot(
            stage="Final",
            front_roles=[StageRoleUnit(name="景元", row="front", is_carry=True)],
            back_roles=[StageRoleUnit(name="星期日", row="back")],
            active_bonds={"召唤": 2},
        ),
        quality_weight=3.0,
        bookmarks=2000,
    )
    scorer = LineupModelScorer(policy_engine=pe, enabled=True)
    scorer._guides = [joy_guide, summon_guide]
    scorer._loaded = True
    scorer._available = True
    # 模拟位面 2 已锁死主 C 为景元，即便场上混入多名欢愉卡，推荐主羁绊仍必须落在景元自己的主攻羁绊「召唤」
    scorer.commitment.state.locked_guide_id = "g_jy_summon"
    scorer.commitment.state.locked_primary_carry = "景元"
    scorer.commitment.state.locked_main_bond = "召唤"
    scorer.commitment.state.lock_plane = 2
    pe.lineup_model_scorer = scorer

    sug = scorer.suggest_dual_bonds(
        board_roles=["景元", "银狼LV.999", "火花", "爻光"],
        stage_plane=2,
        offensive_bonds=["召唤", "欢愉", "连击", "追击"],
    )
    assert sug is not None
    assert sug["locked_primary_carry"] == "景元"
    assert sug["main_bond"] == "召唤"
