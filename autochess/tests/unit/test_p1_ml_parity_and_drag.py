# -*- coding: utf-8 -*-
"""P1-H2 验收测试：ML Train-Serve 参数 Parity、16:9 归一化锚点黑边补偿、拖拽落点回读防脏台账。"""
from __future__ import annotations

import pathlib
import sys
from unittest import mock

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.agent_bridge.runtime import CurrencyWarsBridge
from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.lineup_model_scorer import (
    build_live_score_kwargs,
    infer_stage_phase,
)
from core.decision.rules.shop_rules import ShopRules
from core.decision.rules.supply_rules import SupplyRules
from core.infra.geometry import (
    UILayoutAnchors,
    get_anchor_pos,
    get_content_viewport,
    normalized_box_to_pixels,
)
from core.ml.feature_extractor import LineupFeatureExtractor
from core.ml.schema import GuideLineupRecord, StageLineupSnapshot, StageRoleUnit
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.modals.base import click_safe_exit
from core.state_machine.subtasks.interaction import (
    drag_safe,
    drag_with_readback,
    verify_local_slot_roi_changed,
)


class _DummyExecutor:
    def __init__(self, *, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self.clicks = []
        self.click_boxes = []
        self.drags = []
        # 与真实 ActionExecutor 保持一致：实机(dry_run=False)路径会先经过
        # runtime._check_foreground_for_live_input 的前台守护，该守护必须能查询窗口句柄。
        self._hwnd = 424242

    def get_game_hwnd(self, hwnd=None):
        return hwnd or self._hwnd

    def is_game_foreground(self, hwnd=None):
        return True

    def click(self, x, y, **kwargs):
        self.clicks.append((int(x), int(y), dict(kwargs)))
        return {"pos": (int(x), int(y)), "skipped": False}

    def click_box(self, box, **kwargs):
        self.click_boxes.append((list(box), dict(kwargs)))
        return {"box": list(box), "skipped": False}

    def drag(self, sx, sy, ex, ey, **kwargs):
        self.drags.append((int(sx), int(sy), int(ex), int(ey), dict(kwargs)))
        return {"from": (int(sx), int(sy)), "to": (int(ex), int(ey)), "skipped": False}


class _DummyCapturer:
    def __init__(self, frames):
        self._frames = list(frames)
        self.is_running = True

    def get_latest_frame(self, timeout=0.2):
        if self._frames:
            return self._frames.pop(0)
        return None

    def capture_single_frame(self):
        if self._frames:
            return self._frames.pop(0)
        return None


class _DummyRecognizer:
    def __init__(self, reports):
        self._reports = list(reports)

    def recognize(self, frame, run_ocr=False, run_metric=True):
        if self._reports:
            return self._reports.pop(0)
        return {"detections": []}


class _SpyScorer:
    is_available = True
    has_guides = False

    def __init__(self) -> None:
        self.captured_calls = []

    def score_candidates(self, board_roles, bench_roles, candidate_roles, **kwargs):
        self.captured_calls.append({
            "board_roles": list(board_roles),
            "bench_roles": list(bench_roles),
            "candidate_roles": list(candidate_roles),
            "kwargs": dict(kwargs),
        })
        return {str(c): 12.5 for c in candidate_roles}


def _base_report() -> dict:
    return {
        "resolution": (1920, 1080),
        "detections": [
            {"class_name": "slot_front", "name": "阿格莱雅", "star": 2, "is_empty": False, "box": [620, 360, 740, 480], "center": (680, 420), "similarity": 0.96},
            {"class_name": "slot_front", "name": "empty", "is_empty": True, "box": [780, 360, 900, 480], "center": (840, 420), "similarity": 0.0},
            {"class_name": "slot_front", "name": "星期日", "star": 1, "is_empty": False, "box": [620, 560, 740, 680], "center": (680, 620), "similarity": 0.95},
            {"class_name": "slot_bench", "name": "风堇", "star": 1, "is_empty": False, "box": [320, 860, 420, 960], "center": (370, 910), "similarity": 0.94},
            {"class_name": "slot_bench", "name": "empty", "is_empty": True, "box": [440, 860, 540, 960], "center": (490, 910), "similarity": 0.0},
            {"class_name": "slot_shop", "name": "刻律德菈", "is_empty": False, "box": [450, 500, 610, 740], "center": (530, 620), "similarity": 0.93, "ocr_text": "刻律德菈 连击 4"},
            {"class_name": "slot_item", "name": "折叠小刀", "is_empty": False, "box": [1680, 320, 1740, 380], "center": (1710, 350), "similarity": 0.91},
            {"class_name": "btn_battle", "box": [1680, 650, 1880, 740], "center": (1780, 695), "ocr_text": "出战"},
        ],
        "extra_info": {
            "gold": 37,
            "hp": 78,
            "stage_code": "2-3",
            "current_pop": 2,
            "max_pop": 6,
        },
        "all_ocr_text": "2-3 金币37 刻律德菈 出战",
    }


class TestMLTrainServeParity:
    def test_infer_stage_phase_unified_precedence(self):
        assert infer_stage_phase(stage_code="2-3") == {"stage_plane": 2, "eval_stage": "mid", "stage_code": "2-3"}
        assert infer_stage_phase(stage_code="3-5", max_pop=5, round_num=2) == {"stage_plane": 3, "eval_stage": "late", "stage_code": "3-5"}
        assert infer_stage_phase(max_pop=8, round_num=1) == {"stage_plane": 3, "eval_stage": "late", "stage_code": ""}
        assert infer_stage_phase(max_pop=6, round_num=1) == {"stage_plane": 2, "eval_stage": "mid", "stage_code": ""}
        assert infer_stage_phase(round_num=8) == {"stage_plane": 2, "eval_stage": "mid", "stage_code": ""}
        assert infer_stage_phase(eval_stage="late") == {"stage_plane": 3, "eval_stage": "late", "stage_code": ""}

    def test_build_live_score_kwargs_preserves_zero_values(self):
        pe = CurrencyWarPolicyEngine()
        ctx = PerceptionContext(resolution=(1920, 1080), detections=[], extra_info={"stage_code": "1-2", "gold": 0, "current_pop": 0, "max_pop": 3})
        kw = build_live_score_kwargs(pe, ctx=ctx, board_roles=[], bench_roles=[])
        assert kw["gold"] == 0
        assert kw["current_pop"] == 0
        assert kw["max_pop"] == 3
        assert kw["stage_plane"] == 1
        assert kw["stage_code"] == "1-2"

    def test_shop_supply_and_agent_hints_feature_parity(self):
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "连击"
        pe.support_bond = "治疗"
        pe.support_bonds = ("治疗",)
        pe.lineup_commitment.commit_guide(
            "guide_parity_1",
            main_bond="连击",
            carry_roles=["阿格莱雅"],
            final_roles=["阿格莱雅", "星期日", "刻律德菈", "风堇"],
            stage_roles=["阿格莱雅", "星期日", "刻律德菈"],
            stage_plane=2,
        )

        GLOBAL_MATCH_STATE.reset_for_new_match()
        try:
            GLOBAL_MATCH_STATE.stage = "2-3"
            GLOBAL_MATCH_STATE.set_investment_environment("连击概念股")
            GLOBAL_MATCH_STATE.add_investment_strategy("市场活力")
            GLOBAL_MATCH_STATE.sync_bag_items([{"item_name": "轮滑鞋"}])

            board_units = [
                {"role_name": "阿格莱雅", "is_occupied": True},
                {"role_name": "星期日", "is_occupied": True},
            ]
            bench_units = [{"role_name": "风堇", "is_occupied": True}]

            ledger = BoardLedger(policy_engine=pe)
            ledger.current_gold = 37
            ledger.current_pop = 2
            ledger.max_capacity = 6

            # 1. 商店入口
            shop_spy = _SpyScorer()
            pe.lineup_model_scorer = shop_spy
            shop_ctx = PerceptionContext(
                resolution=(1920, 1080),
                detections=[],
                extra_info={"stage_code": "2-3", "gold": 37, "current_pop": 2, "max_pop": 6, "_ledger_bag_items": ["轮滑鞋"]},
            )
            ShopRules.plan_shop_decision(
                pe,
                bench_units=bench_units,
                gold=37,
                shop_cards=[{"name": "刻律德菈", "cost": 4, "box": [450, 500, 610, 740], "center": (530, 620)}],
                field_units=board_units,
                current_pop=2,
                max_pop=6,
                stage="2-3",
                ctx=shop_ctx,
                ledger=ledger,
            )
            assert len(shop_spy.captured_calls) == 1
            shop_kw = shop_spy.captured_calls[0]["kwargs"]

            # 2. 补给入口
            supply_spy = _SpyScorer()
            pe.lineup_model_scorer = supply_spy
            supply_ctx = PerceptionContext(
                resolution=(1920, 1080),
                detections=[
                    {"class_name": "slot_shop", "name": "刻律德菈", "box": [450, 500, 610, 740], "center": (530, 620)},
                    {"class_name": "slot_item", "name": "轮滑鞋", "box": [460, 420, 520, 480], "center": (490, 450)},
                ],
                extra_info={"stage_code": "2-3", "gold": 37, "current_pop": 2, "max_pop": 6, "_ledger": ledger, "_ledger_bag_items": ["轮滑鞋"]},
            )
            SupplyRules.plan_supply_decision(pe, supply_ctx, field_units=board_units, bench_units=bench_units)
            assert len(supply_spy.captured_calls) == 1
            supply_kw = supply_spy.captured_calls[0]["kwargs"]

            # 3. Agent observe(with_hints=True) 入口
            bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
            hints_spy = _SpyScorer()
            pe.lineup_model_scorer = hints_spy
            bridge._policy_engine_hint = pe
            rep = _base_report()
            # 保持与 shop/supply 一致的背包散件与场上/备战阵容
            for d in rep["detections"]:
                if d.get("class_name") == "slot_item":
                    d["name"] = "轮滑鞋"
            dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            snap = bridge.observe(frame_override=dummy_frame, report_override=rep, with_hints=True)
            assert snap["ok"] is True
            assert len(hints_spy.captured_calls) == 1
            hints_kw = hints_spy.captured_calls[0]["kwargs"]

            # 参数级 Parity 校验（消除假默认值 20/4/6 与缺失环境/策略/装备/锁）
            for kw in (shop_kw, supply_kw, hints_kw):
                assert kw["gold"] == 37
                assert kw["current_pop"] == 2
                assert kw["max_pop"] == 6
                assert kw["stage_plane"] == 2
                assert kw["stage_code"] == "2-3"
                assert kw["environment"] == "连击概念股"
                assert kw["strategies"] == ("市场活力",)
                assert kw["items"] == ("轮滑鞋",)
                assert kw["main_bond"] == "连击"
                assert kw["locked_guide"] == "guide_parity_1"

            assert shop_kw == supply_kw == hints_kw

            # 40 维特征级 Parity 校验
            guide = GuideLineupRecord(
                post_id="guide_parity_1",
                title="连击测试攻略",
                roles=["阿格莱雅", "星期日", "刻律德菈", "风堇"],
                main_bond="连击",
                support_bond="治疗",
                main_carries=["阿格莱雅"],
                recommended_environments=["连击概念股"],
                preferred_strategies=["市场活力"],
                core_equipments=["轮滑鞋"],
                early_stage=StageLineupSnapshot(
                    stage="Early",
                    front_roles=[StageRoleUnit(name="阿格莱雅", row="前排"), StageRoleUnit(name="星期日", row="前排")],
                    back_roles=[StageRoleUnit(name="风堇", row="后排")],
                ),
                mid_stage=StageLineupSnapshot(
                    stage="Mid",
                    front_roles=[StageRoleUnit(name="阿格莱雅", row="前排"), StageRoleUnit(name="星期日", row="前排")],
                    back_roles=[StageRoleUnit(name="刻律德菈", row="后排"), StageRoleUnit(name="风堇", row="后排")],
                ),
                final_stage=StageLineupSnapshot(
                    stage="Final",
                    front_roles=[StageRoleUnit(name="阿格莱雅", row="前排"), StageRoleUnit(name="星期日", row="前排")],
                    back_roles=[StageRoleUnit(name="刻律德菈", row="后排"), StageRoleUnit(name="风堇", row="后排")],
                ),
                quality_weight=3.0,
            )
            ext = LineupFeatureExtractor(policy_engine=pe, guide_records=[guide])
            f_shop = ext.extract_batch(board_units, bench_units, ["刻律德菈"], **shop_kw)
            f_supply = ext.extract_batch(board_units, bench_units, ["刻律德菈"], **supply_kw)
            f_hints = ext.extract_batch(board_units, bench_units, ["刻律德菈"], **hints_kw)
            np.testing.assert_array_equal(f_shop, f_supply)
            np.testing.assert_array_equal(f_shop, f_hints)
        finally:
            GLOBAL_MATCH_STATE.reset_for_new_match()


class TestNormalizedAnchorGeometry:
    def test_16_9_resolution_is_100_percent_pixel_identical(self):
        for w, h in ((1920, 1080), (2560, 1440), (1280, 720)):
            assert get_content_viewport(w, h) == (0, 0, w, h)
            for nx, ny in ((0.0475, 0.85), (0.5, 0.5), (0.9525, 0.85)):
                assert get_anchor_pos((nx, ny), w, h) == (int(round(nx * w)), int(round(ny * h)))
            assert normalized_box_to_pixels([0.25, 0.25, 0.75, 0.75], w, h) == [
                int(round(0.25 * w)),
                int(round(0.25 * h)),
                int(round(0.75 * w)),
                int(round(0.75 * h)),
            ]

    def test_2562x1479_blackbar_compensation_and_modals_runtime_parity(self):
        # 2562x1479 非 16:9 窗口：vp_h=1441, offset_y=(1479-1441)//2=19
        ox, oy, vw, vh = get_content_viewport(2562, 1479)
        assert (ox, oy, vw, vh) == (0, 19, 2562, 1441)

        # 对比旧逻辑 round(0.87*1479)=1287 vs 新逻辑 19+round(0.87*1441)=1273（消除 14px 偏移）
        _, new_y = get_anchor_pos((0.5, 0.87), 2562, 1479)
        naive_y = int(round(0.87 * 1479))
        assert naive_y - new_y == 14

        # modals/base.py click_safe_exit 与 runtime.py safe_exit / click / drag 完全同源
        expected_safe = UILayoutAnchors.get_anchor_pos((0.0475, 0.85), 2562, 1479)
        assert expected_safe == (122, 1244)  # 旧乘 cap_h 为 (122, 1257)

        modal_exe = _DummyExecutor(dry_run=True)
        ctx_2562 = PerceptionContext(resolution=(2562, 1479), detections=[])
        assert click_safe_exit(modal_exe, ctx_2562) is True
        modal_box = modal_exe.click_boxes[0][0]
        modal_center = ((modal_box[0] + modal_box[2]) // 2, (modal_box[1] + modal_box[3]) // 2)
        assert modal_center == expected_safe

        bridge_exe = _DummyExecutor(dry_run=True)
        bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True, executor=bridge_exe)
        bridge._last_ctx = ctx_2562
        res_exit = bridge.execute("safe_exit")
        assert res_exit["ok"] is True
        assert tuple(res_exit["detail"]["center"]) == expected_safe

        res_click = bridge.execute("click", {"x": 0.5, "y": 0.87, "normalized": True})
        assert res_click["ok"] is True
        assert bridge_exe.clicks[-1][:2] == get_anchor_pos((0.5, 0.87), 2562, 1479)

        res_box = bridge.execute("click", {"box": [0.25, 0.25, 0.75, 0.87], "normalized": True})
        assert res_box["ok"] is True
        assert bridge_exe.click_boxes[-1][0] == [float(v) for v in normalized_box_to_pixels([0.25, 0.25, 0.75, 0.87], 2562, 1479)]

        res_drag = bridge.execute("drag", {"x1": 0.2, "y1": 0.87, "x2": 0.5, "y2": 0.5, "normalized": True})
        assert res_drag["ok"] is True
        sx, sy, ex, ey, _ = bridge_exe.drags[-1]
        assert (sx, sy) == get_anchor_pos((0.2, 0.87), 2562, 1479)
        assert (ex, ey) == get_anchor_pos((0.5, 0.5), 2562, 1479)

    def test_21_9_ultrawide_horizontal_blackbar_compensation(self):
        assert get_content_viewport(2560, 1080) == (320, 0, 1920, 1080)
        assert get_anchor_pos((0.0, 0.5), 2560, 1080) == (320, 540)
        assert get_anchor_pos((1.0, 0.5), 2560, 1080) == (2240, 540)


class TestDragDropReadbackAndLedger:
    def test_interaction_drag_safe_readback_and_dry_run_bypass(self):
        dry_exe = _DummyExecutor(dry_run=True)
        meta_dry = {}
        assert drag_safe(dry_exe, (100, 100), (300, 300), 1920, 1080, verify_fn=lambda: False, result_out=meta_dry) is True

        live_exe = _DummyExecutor(dry_run=False)
        fail_res = drag_with_readback(live_exe, (100, 100), (300, 300), 1920, 1080, verify_fn=lambda: False)
        assert fail_res == {"ok": False, "reason": "drag_no_drop"}

        ok_res = drag_with_readback(live_exe, (100, 100), (300, 300), 1920, 1080, verify_fn=lambda: True)
        assert ok_res == {"ok": True, "reason": ""}

        pre = np.full((120, 120, 3), 40, dtype=np.uint8)
        same = pre.copy()
        changed = pre.copy()
        changed[30:70, 30:70] = 200
        assert verify_local_slot_roi_changed(pre, same, [30, 30, 70, 70]) is False
        assert verify_local_slot_roi_changed(pre, changed, [30, 30, 70, 70]) is True

    def _make_live_bridge(self, pre_frame, post_frames, post_reports=None):
        exe = _DummyExecutor(dry_run=False)
        cap = _DummyCapturer(post_frames)
        rec = _DummyRecognizer(post_reports) if post_reports is not None else None
        bridge = CurrencyWarsBridge(dry_run=False, lazy_vision=True, executor=exe, capturer=cap, recognizer=rec)
        bridge.observe(frame_override=pre_frame, report_override=_base_report())
        return bridge

    def test_deploy_no_drop_does_not_dirty_ledger_and_success_commits(self):
        frame = np.full((1080, 1920, 3), 10, dtype=np.uint8)
        # 未落地：风堇仍在 bench:0，front:1 仍空
        no_drop_rep = _base_report()
        bridge_fail = self._make_live_bridge(frame, [frame.copy()], [no_drop_rep])
        res_fail = bridge_fail.execute("deploy", {"bench": 0, "to": "front:1", "readback_delay_s": 0.0})
        assert res_fail["ok"] is False
        assert res_fail["reason"] == "drag_no_drop"
        assert any(b.is_occupied and b.role_name == "风堇" for b in bridge_fail.ledger.bench_slots)
        assert not any(f.is_occupied and f.role_name == "风堇" for f in bridge_fail.ledger.field_slots)

        # 成功落地：bench:0 变空，front:1 变为风堇
        drop_rep = _base_report()
        for d in drop_rep["detections"]:
            if d["class_name"] == "slot_bench" and d["center"] == (370, 910):
                d["name"] = "empty"
                d["is_empty"] = True
            elif d["class_name"] == "slot_front" and d["center"] == (840, 420):
                d["name"] = "风堇"
                d["is_empty"] = False
        bridge_ok = self._make_live_bridge(frame, [frame.copy()], [drop_rep])
        res_ok = bridge_ok.execute("deploy", {"bench": 0, "to": "front:1", "readback_delay_s": 0.0})
        assert res_ok["ok"] is True
        assert any(f.is_occupied and f.role_name == "风堇" for f in bridge_ok.ledger.field_slots)

    def test_swap_sell_equip_readback_no_drop_and_success(self):
        frame = np.full((1080, 1920, 3), 10, dtype=np.uint8)

        # 1. swap 未落地 vs 落地
        b_swap_fail = self._make_live_bridge(frame, [frame.copy()], [_base_report()])
        r_swap_fail = b_swap_fail.execute("swap", {"a": "front:0", "b": "back:0", "readback_delay_s": 0.0})
        assert r_swap_fail["ok"] is False and r_swap_fail["reason"] == "drag_no_drop"
        front0_before = sorted(b_swap_fail.ledger.field_slots, key=lambda s: s.slot_id)[0]
        assert front0_before.role_name == "阿格莱雅"

        swap_ok_rep = _base_report()
        for d in swap_ok_rep["detections"]:
            if d["class_name"] == "slot_front" and d["center"] == (680, 420):
                d["name"] = "星期日"
            elif d["class_name"] == "slot_front" and d["center"] == (680, 620):
                d["name"] = "阿格莱雅"
        b_swap_ok = self._make_live_bridge(frame, [frame.copy()], [swap_ok_rep])
        r_swap_ok = b_swap_ok.execute("swap", {"a": "front:0", "b": "back:0", "readback_delay_s": 0.0})
        assert r_swap_ok["ok"] is True

        # 2. sell 未落地不记金币与清槽 vs 落地提交
        b_sell_fail = self._make_live_bridge(frame, [frame.copy()], [_base_report()])
        gold_before = b_sell_fail.ledger.current_gold
        r_sell_fail = b_sell_fail.execute("sell", {"bench": 0, "readback_delay_s": 0.0})
        assert r_sell_fail["ok"] is False and r_sell_fail["reason"] == "drag_no_drop"
        assert b_sell_fail.ledger.current_gold == gold_before
        assert any(b.is_occupied and b.role_name == "风堇" for b in b_sell_fail.ledger.bench_slots)

        sell_ok_rep = _base_report()
        for d in sell_ok_rep["detections"]:
            if d["class_name"] == "slot_bench" and d["center"] == (370, 910):
                d["name"] = "empty"
                d["is_empty"] = True
        b_sell_ok = self._make_live_bridge(frame, [frame.copy()], [sell_ok_rep])
        r_sell_ok = b_sell_ok.execute("sell", {"bench": 0, "readback_delay_s": 0.0})
        assert r_sell_ok["ok"] is True
        assert not any(b.is_occupied and b.role_name == "风堇" for b in b_sell_ok.ledger.bench_slots)

        # 3. equip 未落地 vs 落地（背包唯一装备消失）
        b_eq_fail = self._make_live_bridge(frame, [frame.copy()], [_base_report()])
        r_eq_fail = b_eq_fail.execute("equip", {"bag": 0, "to": "front:0", "readback_delay_s": 0.0})
        assert r_eq_fail["ok"] is False and r_eq_fail["reason"] == "drag_no_drop"

        eq_ok_rep = _base_report()
        eq_ok_rep["detections"] = [d for d in eq_ok_rep["detections"] if d.get("class_name") != "slot_item"]
        b_eq_ok = self._make_live_bridge(frame, [frame.copy()], [eq_ok_rep])
        r_eq_ok = b_eq_ok.execute("equip", {"bag": 0, "to": "front:0", "readback_delay_s": 0.0})
        assert r_eq_ok["ok"] is True

    def test_roi_pixel_diff_fallback_when_recognizer_absent(self):
        pre = np.full((1080, 1920, 3), 25, dtype=np.uint8)
        post_same = pre.copy()
        b_fail = self._make_live_bridge(pre, [post_same], post_reports=None)
        r_fail = b_fail.execute("deploy", {"bench": 0, "to": "front:1", "readback_delay_s": 0.0})
        assert r_fail["ok"] is False and r_fail["reason"] == "drag_no_drop"

        post_changed = pre.copy()
        post_changed[860:960, 320:420] = 210
        b_ok = self._make_live_bridge(pre, [post_changed], post_reports=None)
        r_ok = b_ok.execute("deploy", {"bench": 0, "to": "front:1", "readback_delay_s": 0.0})
        assert r_ok["ok"] is True
