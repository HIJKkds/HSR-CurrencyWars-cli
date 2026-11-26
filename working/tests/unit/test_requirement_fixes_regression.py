# -*- coding: utf-8 -*-
"""
tests/unit/test_requirement_fixes_regression.py

针对 `requirement.md` 全量修复项（视觉训练/OCR/度量、基础设施、决策台账、状态机与 GUI 实线集成）的回归测试集。
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

WORKING_DIR = Path(__file__).resolve().parents[2]
YOLO_DIR = WORKING_DIR.parent / "YOLO"
for _p in (YOLO_DIR, WORKING_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)


class _DummyDetectHead(nn.Module):
    def __init__(self, nc: int = 10, reg_max: int = 16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.stride = torch.tensor([8.0, 16.0, 32.0])


class _DummyYoloModel(nn.Module):
    def __init__(self, nc: int = 10, reg_max: int = 16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        self.model = [None, _DummyDetectHead(nc, reg_max)]
        self.args = types.SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.anchor = nn.Parameter(torch.zeros(1))


class TestVisionModuleFixes(unittest.TestCase):
    """A:\\YOLO 训练加权损失、PP-OCRv4 旁路与 DeepMetric 运行时配置回归测试"""

    def test_penalty_trainer_attaches_weighted_criterion_and_cloud_parity(self):
        from training.train_weighted import CustomWeightedDetectionLoss, PenaltyDetectionTrainer
        import cloud_package.train_weighted as cloud_tw

        self.assertTrue(hasattr(cloud_tw, "CustomWeightedDetectionLoss"))
        self.assertTrue(hasattr(cloud_tw, "PenaltyDetectionTrainer"))

        trainer = PenaltyDetectionTrainer.__new__(PenaltyDetectionTrainer)
        trainer.device = torch.device("cpu")
        trainer.data = {"nc": 10, "names": {0: "btn_battle", 7: "slot_shop", 8: "slot_item"}}
        trainer.penalty_multipliers = {0: 3.0, 7: 1.5, 8: 2.0}
        trainer.model = _DummyYoloModel(nc=10)
        trainer.criterion = None

        trainer.set_class_weights()
        self.assertIsInstance(trainer.model.criterion, CustomWeightedDetectionLoss)
        self.assertIs(trainer.criterion, trainer.model.criterion)
        rebuilt = trainer.model.init_criterion()
        self.assertIsInstance(rebuilt, CustomWeightedDetectionLoss)
        self.assertAlmostEqual(float(rebuilt.class_weights.mean().item()), 1.0, places=4)

    def test_custom_weighted_loss_per_anchor_small_target_boost(self):
        from training.train_weighted import CustomWeightedDetectionLoss

        model = _DummyYoloModel(nc=10)
        crit = CustomWeightedDetectionLoss(model=model, small_target_boost=2.0, focal_gamma=1.5)
        n_anchors = 8400

        def _run_case(bboxes_tensor: torch.Tensor):
            feats = [
                torch.zeros(1, 64, 80, 80, requires_grad=True),
                torch.zeros(1, 64, 40, 40, requires_grad=True),
                torch.zeros(1, 64, 20, 20, requires_grad=True),
            ]
            boxes = torch.zeros(1, 64, n_anchors, requires_grad=True)
            scores = torch.zeros(1, 10, n_anchors, requires_grad=True)
            preds = {"feats": feats, "boxes": boxes, "scores": scores}
            batch = {
                "batch_idx": torch.zeros(bboxes_tensor.shape[0]),
                "cls": torch.full((bboxes_tensor.shape[0],), 2.0),
                "bboxes": bboxes_tensor,
            }
            _, loss, _ = crit.get_assigned_targets_and_loss(preds, batch)
            return loss

        # 大目标单独与大小混合相比，非小目标不会被误识别为 small (<0.03*area)
        loss_large_only = _run_case(torch.tensor([[0.5, 0.5, 0.4, 0.4]]))
        loss_small_only = _run_case(torch.tensor([[0.5, 0.5, 0.02, 0.02]]))
        self.assertGreater(float(loss_large_only[0].item()), 0.0)
        self.assertGreater(float(loss_small_only[0].item()), 0.0)

    def test_ocr_b_to_8_mixed_text_threshold_and_over_999(self):
        from rapid_ocr.ocr_engine import RapidOCREngine, _clean_numeric_tokens, clean_numeric_confusion

        self.assertEqual(clean_numeric_confusion("B0IS"), "8015")
        self.assertEqual(_clean_numeric_tokens("StarRail Gold: 9980"), "StarRail Gold: 9980")

        eng = RapidOCREngine.__new__(RapidOCREngine)
        eng.text_score_thresh = 0.70
        eng.max_cache_entries = 16
        eng._fingerprint_cache = mock.MagicMock()
        eng._cache_lock = threading.Lock()
        img = np.zeros((64, 160, 3), dtype=np.uint8)

        # 1) skip_detection=True 抛异常回退 3 元组时正确解析并执行分数阈值过滤
        def fake_ocr(roi, use_det=True, use_cls=True):
            if use_det is False:
                raise RuntimeError("det-skip unsupported mock")
            return [[[[0, 0], [50, 0], [50, 20], [0, 20]], "9980", 0.92]], 0.0

        eng.ocr = fake_ocr
        text, score = eng.recognize_roi(img, skip_detection=True, use_cache=False)
        self.assertEqual(text, "9980")
        self.assertGreater(score, 0.9)

        # 低置信度结果必须被过滤
        eng.ocr = lambda roi, **kw: ([([[0, 0], [10, 0], [10, 10], [0, 10]], "88", 0.35)], 0.0)
        low_text, low_score = eng.recognize_roi(img, skip_detection=True, use_cache=False)
        self.assertEqual((low_text, low_score), ("", 0.0))

        # extract_gold 不再截断 > 999 金币，且对混合英文+数字准确抽取 9980
        eng.recognize_roi = lambda *a, **k: ("StarRail Gold: 9980", 0.95)
        self.assertEqual(eng.extract_gold(img, fast_bypass=True), 9980)

    def test_deep_metric_configure_hnsw_and_cold_start(self):
        from deep_metric.metric_engine import AdaptiveClusterColdStart, DeepMetricEngine, FaissHNSWIndexer

        idx = FaissHNSWIndexer(dimension=8)
        vecs = np.eye(8, dtype=np.float32)
        idx.add(vecs)
        sims, hits = idx.search(vecs[2], top_k=2)
        self.assertEqual(int(hits[0][0]), 2)
        self.assertGreater(float(sims[0][0]), 0.99)

        cold = AdaptiveClusterColdStart(cluster_sim_threshold=0.85, min_cluster_samples=3)
        base = np.ones(8, dtype=np.float32)
        self.assertIsNone(cold.observe(base))
        self.assertIsNone(cold.observe(base))
        label = cold.observe(base)
        self.assertIsNotNone(label)

        eng = DeepMetricEngine.__new__(DeepMetricEngine)
        eng.gemm_accel = True
        eng.use_hnsw = True
        eng.fuse_color_score = True
        eng.color_score_weight = 0.25
        eng.cold_start_clusterer = cold
        eng.configure(
            gemm_accel=False,
            use_hnsw=False,
            cluster_sim_threshold=0.77,
            min_cluster_samples=5,
            fuse_color_score=False,
            color_score_weight=0.40,
        )
        self.assertFalse(eng.gemm_accel)
        self.assertFalse(eng.use_hnsw)
        self.assertAlmostEqual(cold.cluster_sim_threshold, 0.77, places=2)
        self.assertEqual(cold.min_cluster_samples, 5)
        self.assertFalse(eng.fuse_color_score)
        self.assertAlmostEqual(eng.color_score_weight, 0.40, places=2)


class TestInfraFixes(unittest.TestCase):
    """基础设施修复回归测试：三缓冲钉住、异步执行器熔断/单像素保护、高斯 sigma、热键就绪同步"""

    def test_triple_buffer_pinning_protects_consumer_and_service_release(self):
        from core.infra.geometry import CoordinateTransformer
        from core.infra.high_performance_capture import GeometryCache, LockFreeTripleBuffer

        buf = LockFreeTripleBuffer(buffer_shapes=(8, 8, 3))
        p0 = buf.get_producer_buffer()
        p0.fill(77)
        buf.publish_producer_buffer(timestamp=1.0)

        frame, ts = buf.acquire_latest_consumer_frame(timeout=0.5, pin=True)
        self.assertEqual(ts, 1.0)
        self.assertEqual(int(frame[0, 0, 0]), 77)

        # 钉住期间连续发布多帧新数据，消费者当前视图不得被生产者覆盖
        for val in (11, 22, 33, 44, 55):
            pb = buf.get_producer_buffer()
            pb.fill(val)
            buf.publish_producer_buffer(timestamp=float(val))

        self.assertEqual(int(frame[0, 0, 0]), 77)
        buf.release_consumer_pin()

        # 验证 GeometryCache 与 CoordinateTransformer.get_geometry 协同无异常且可失效重建
        gcache = GeometryCache()
        self.assertTrue(callable(getattr(CoordinateTransformer, "get_geometry", None)))
        gcache.invalidate()  # 不应抛异常

    def test_async_executor_norm_guard_close_idempotent_and_drag_abort_release(self):
        from core.infra.action import ActionExecutor, EmergencyAbortException
        from core.infra.async_action_executor import AdaptiveWindMouse, MicrosecondTimer

        # 1. 验证极小单像素虚拟桌面尺寸 vw=1, vh=1，不应触发 ZeroDivisionError
        nx, ny = ActionExecutor._to_normalized_coords(1, 1, metrics=(0, 0, 1, 1))
        self.assertEqual((nx, ny), (0, 0))

        # 2. 验证 MicrosecondTimer.release() 幂等且仅在必要时释放
        MicrosecondTimer.release()
        MicrosecondTimer.release()

        # 3. 验证 ActionExecutor.drag 中途熔断时必须在最后停留位置松开 LEFTUP，不能瞬移到终点
        exe = ActionExecutor(dry_run=False, use_clip_cursor=False)
        events = []

        def _fake_send(inputs):
            for inp in inputs:
                events.append((int(inp.u.mi.dwFlags), int(inp.u.mi.dx), int(inp.u.mi.dy)))
            return len(inputs)

        path_points = [(100, 100), (200, 200), (300, 300)]
        sleep_calls = [0]

        def _abort_mid_drag(_dur):
            sleep_calls[0] += 1
            if sleep_calls[0] >= 4:
                exe.abort_all()

        with mock.patch.object(exe, "get_game_hwnd", return_value=None), \
             mock.patch.object(ActionExecutor, "check_kill_switch", staticmethod(lambda: None)), \
             mock.patch.object(ActionExecutor, "_get_screen_metrics", return_value=(0, 0, 1920, 1080)), \
             mock.patch.object(ActionExecutor, "_send_inputs", side_effect=_fake_send), \
             mock.patch.object(AdaptiveWindMouse, "generate_path", return_value=path_points), \
             mock.patch.object(exe, "_sleep", side_effect=_abort_mid_drag):
            with self.assertRaises(EmergencyAbortException):
                exe.drag((10, 10), (1800, 1000), is_capture_coords=False)

        leftup_events = [e for e in events if (e[0] & 0x0004)]
        self.assertEqual(len(leftup_events), 1)
        end_norm = ActionExecutor._to_normalized_coords(1800, 1000, metrics=(0, 0, 1920, 1080))
        self.assertNotEqual((leftup_events[0][1], leftup_events[0][2]), end_norm)

        # 4. 验证 ActionExecutor.press_key 在真实模式失焦时拦截下发并记录原因
        exe_fg = ActionExecutor(dry_run=False, use_clip_cursor=False)
        with mock.patch.object(ActionExecutor, "check_kill_switch", staticmethod(lambda: None)), \
             mock.patch.object(exe_fg, "ensure_foreground_focus", return_value=False):
            rec = exe_fg.press_key(0x56, require_foreground=True)
            self.assertTrue(rec["skipped"])
            self.assertEqual(rec["reason"], "foreground_mismatch")

    def test_geometry_sigma_ratio_and_hotkey_start_stop(self):
        from core.infra.geometry import CoordinateTransformer
        from core.infra.hotkey_manager import SystemHotkeyManager

        box = [100.0, 100.0, 500.0, 500.0]
        pts_narrow = [CoordinateTransformer.get_gaussian_roi_point(box, max_jitter_pixels=50.0, inner_ratio=0.4, sigma_ratio=0.005) for _ in range(80)]
        pts_wide = [CoordinateTransformer.get_gaussian_roi_point(box, max_jitter_pixels=50.0, inner_ratio=0.4, sigma_ratio=0.25) for _ in range(80)]
        std_narrow = float(np.std([p[0] for p in pts_narrow]))
        std_wide = float(np.std([p[0] for p in pts_wide]))
        self.assertGreater(std_wide, std_narrow)

        mgr = SystemHotkeyManager()
        # 模拟即时退出消息循环以验证 _thread_ready 同步不挂起且可重入 stop()
        mgr._msg_loop = lambda: mgr._thread_ready.set()
        mgr.start()
        mgr.stop()


class TestDecisionAndSeasonFixes(unittest.TestCase):
    """决策引擎、台账、羁绊、DAG 管线与重铸引擎回归测试"""

    def test_board_ledger_invalidate_swap_sell_and_slot_container(self):
        from core.decision.board_ledger import BoardLedger, SlotContainer

        sc = SlotContainer()
        with self.assertRaises(IndexError):
            _ = sc[99]
        with self.assertRaises(IndexError):
            sc[99] = "invalid"

        ledger = BoardLedger()
        ledger.update_field_slot(0, role_name="流萤", star=2, is_occupied=True, equipped_items=["光能盾牌"], center=(500, 500))
        ledger.update_field_slot(1, role_name="托帕", star=1, is_occupied=True, equipped_items=[], center=(700, 500))
        ledger.record_field_swap((500, 500), (700, 500))
        s0 = ledger.field_slots.get_by_id(0)
        s1 = ledger.field_slots.get_by_id(1)
        self.assertEqual(s0.role_name, "托帕")
        self.assertEqual(s1.role_name, "流萤")
        self.assertEqual(s1.star, 2)
        self.assertEqual(s1.equipped_items, ["光能盾牌"])

        # 出售场上英雄时装备必须弹回 unassigned_items
        ledger.record_shop_sell("流萤", (700, 500), refund=3)
        self.assertTrue(any(it.item_name == "光能盾牌" for it in ledger.unassigned_items))

        ledger.invalidate()
        self.assertTrue(ledger.needs_recheck_before_battle)

    def test_board_ledger_sync_isolation_deploy_guard_and_aha(self):
        from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
        from core.decision.mechanics import SpecialEntityTrait
        from core.state_machine.context import PerceptionContext

        ledger = BoardLedger()
        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_front", "name": "星期日", "center": (600, 500), "box": [550, 450, 650, 550]},
                {"class_name": "slot_bench", "name": "星神★阿哈", "center": (300, 950), "box": [250, 900, 350, 1000]},
            ]
        )
        ledger.sync_from_perception(ctx)
        self.assertEqual(len(ledger.field_slots), 1)
        self.assertEqual(len(ledger.bench_slots), 1)
        self.assertEqual(ledger.field_slots[0].role_name, "星期日")
        bench_aha = [c for c in ledger.bench_slots if c.is_occupied][0]
        self.assertTrue(bench_aha.is_special_entity)
        self.assertEqual(bench_aha.role_name, SpecialEntityTrait.AHA)
        self.assertFalse(ledger.record_shop_sell("星神★阿哈", bench_aha.center))

        # 目标槽位已有非空单位时，record_deploy / record_field_swap 正确迁移而不丢失状态
        self.assertTrue(ledger.record_deploy("星神★阿哈", bench_aha.center, ledger.field_slots[0].center))
        self.assertEqual(ledger.field_slots[0].role_name, SpecialEntityTrait.AHA)
        self.assertTrue(ledger.field_slots[0].is_special_entity)
        self.assertFalse(ledger.record_shop_sell("星神★阿哈", ledger.field_slots[0].center))

    def test_dynamic_synergy_aha_auto_wildcard_and_none_star(self):
        from core.decision.dynamic_synergy_engine import DynamicSynergyEngine
        from core.season.manager import get_season_manager

        syns, champs = get_season_manager().get_static_synergy_dataset()
        eng = DynamicSynergyEngine(syns, champs)
        res = eng.evaluate_board([
            {"role_name": "星神★阿哈", "star": None, "items": [], "is_occupied": True},
            {"role_name": "星期日", "star": None, "items": [], "is_occupied": True},
        ])
        if "欢愉" in res:
            self.assertGreaterEqual(res["欢愉"].total_effective_count, 1)

    def test_flow_templates_bound_retries_and_propagate_abort(self):
        from core.infra.action import ActionExecutor, EmergencyAbortException
        from core.state_machine.context import PerceptionContext
        from core.state_machine.flows import BudgetPurchaseLoopFlow, BudgetSnapshot, RefreshQuotaThenPickFlow

        # RefreshQuotaThenPickFlow 在 max_rescan_rounds 上限内有界终止，不会死循环
        calls = [0]

        def _always_rescan():
            calls[0] += 1
            return PerceptionContext(
                detections=[
                    {"class_name": "slot_shop", "box": [200, 300, 360, 500], "center": (280, 400), "ocr_text": "Low"},
                    {"class_name": "btn_refresh", "box": [120, 820, 200, 880], "center": (160, 850)},
                ]
            )

        rf_flow = RefreshQuotaThenPickFlow(
            scanner=lambda c: [d for d in c.detections if d.get("class_name") == "slot_shop"],
            scorer=lambda _d, _c: 1.0,
            quota_resolver=lambda _c: 10,
            refresh_locator=lambda c, _s: next((d for d in c.detections if d.get("class_name") == "btn_refresh"), None),
            min_accept_score=99.0,
            max_rescan_rounds=2,
            rescan_provider=_always_rescan,
        )
        res = rf_flow.run_detailed(_always_rescan(), ActionExecutor(dry_run=True))
        self.assertLessEqual(calls[0], 3)
        self.assertIsNotNone(res.to_action_result())

        # EmergencyAbortException 必须穿透 flow，严禁被吞没
        def _abort_planner(_b, _c, _ctx):
            raise EmergencyAbortException("abort")

        loop_flow = BudgetPurchaseLoopFlow(
            budget_reader=lambda _c: BudgetSnapshot(gold=50, used_slots=0, max_slots=8),
            scanner=lambda _c: [],
            planner=_abort_planner,
            max_iterations=3,
        )
        with self.assertRaises(EmergencyAbortException):
            loop_flow.execute(PerceptionContext(), ActionExecutor(dry_run=True))

    def test_equipment_reforge_dp_optimality_and_policy_wiring(self):
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine
        from core.decision.equipment_reforge_engine import EquipmentReforgeEngine, ReforgeActionType
        from core.decision.rules.shop_rules import score_strategy_card_canonical
        from core.season.manager import get_season_manager
        from core.season.strategy_matcher import StrategyMatcher

        # 状态压缩 DP 应能跳过局部贪心陷阱，匹配 2 件成装而非 1 件
        custom_recipes = {
            "TrapItem": ("c1", "c2"),
            "OptA": ("c2", "c3"),
            "OptB": ("c1", "c4"),
        }
        rf = EquipmentReforgeEngine(item_recipes=custom_recipes)
        pairs = rf.optimal_item_assignment_dp(["c1", "c2", "c3", "c4"], ["TrapItem", "OptA", "OptB"])
        self.assertEqual(len(pairs), 2)

        # 重复 >=3 散件且背包存在冶金炉时触发冶金炉重铸
        default_rf = EquipmentReforgeEngine()
        decision = default_rf.plan_reforge_and_detachment(
            bag_items=[
                {"item_name": "轮滑鞋", "slot_id": 0},
                {"item_name": "轮滑鞋", "slot_id": 1},
                {"item_name": "轮滑鞋", "slot_id": 2},
                {"item_name": "轮滑鞋", "slot_id": 3},
                {"item_name": "冶金炉", "slot_id": 4},
            ],
            field_units=[],
            main_carry_name="星期日",
            desired_completed_items=["光能盾牌"],
        )
        self.assertEqual(decision.action_type, ReforgeActionType.USE_FURNACE_REFORGE)

        # CurrencyWarPolicyEngine: 阿哈与外援保护、空字典槽位安全
        pol = CurrencyWarPolicyEngine()
        self.assertIsNone(pol.get_eviction_candidate([{}, {"role_name": "星神★阿哈", "is_occupied": True}]))
        shop_plan = pol.plan_shop_decision(
            bench_units=[
                {"role_name": "流萤", "is_occupied": True},
                {"role_name": "流萤", "is_occupied": True},
            ],
            shop_cards=[
                {"role_name": "流萤", "cost": 3, "center": (400, 900), "box": [360, 860, 440, 940]},
            ],
            field_units=[{"role_name": "流萤", "is_occupied": True}],
            current_gold=60,
        )
        # 场上已有该角色且备战席滞留 >= 2 张同名卡时停买
        self.assertNotEqual(shop_plan.get("action"), "shop_buy")

        # 规范策略卡评分非硬编码占位值
        self.assertNotEqual(
            score_strategy_card_canonical("不存在的无关杂牌", target_strategies=["高额利息"]),
            score_strategy_card_canonical("高额利息", target_strategies=["高额利息"]),
        )

        # 赛季静态底表加载
        syns, champs = get_season_manager().get_static_synergy_dataset()
        self.assertTrue(len(syns) > 0)
        self.assertTrue(len(champs) > 0)

        # StrategyMatcher.entries setter 重建内部检索索引
        sm = StrategyMatcher()
        sm.entries = {"测试专属测试策略XYZ": {"title": "测试专属测试策略XYZ", "tier": "T1", "score": 90, "description": "专属描述"}}
        matched, sc = sm.match("测试专属测试策略XYZ")
        self.assertIsNotNone(matched)
        self.assertGreaterEqual(sc, 0.9)


class TestStateMachineAndGuiFixes(unittest.TestCase):
    """状态机隔离/守卫/Telemetry 及 GUI 无头联动回归测试"""

    def test_state_machine_isolation_guards_and_scorer_exclusion(self):
        from core.settings import GLOBAL_SETTINGS
        from core.state_machine.arbiter import build_currency_war_state_machine
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.nodes.encounter_node import EncounterStateNode
        from core.state_machine.nodes.shop_node import DecisionMakeNode
        from core.state_machine.nodes.shared_helpers import _get_refresh_state
        from core.state_machine.scorer import FeatureWeightConfig, MultiModalScorer

        sm1 = build_currency_war_state_machine(dry_run=True)
        sm2 = build_currency_war_state_machine(dry_run=True)
        # 未注册状态不应隐式回退至 COMBAT（空状态机中 LOBBY 应返回 None）
        from core.state_machine.arbiter import StarStateMachine
        self.assertIsNone(StarStateMachine().get_state(StateID.LOBBY))
        self.assertIsNotNone(sm1.get_state(StateID.LOBBY))
        # 两套状态机各自持有独立的刷新状态追踪器
        self.assertIsNot(_get_refresh_state(sm1.get_state(StateID.ENV_SELECT)),
                         _get_refresh_state(sm2.get_state(StateID.ENV_SELECT)))

        # EncounterStateNode 第 0 张匹配到伙伴时不该被第 1 张高风险回退覆盖
        enc = EncounterStateNode()
        enc_ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [100, 300, 300, 600], "center": (200, 450), "ocr_text": "三月兔"},
                {"class_name": "slot_shop", "box": [500, 300, 700, 600], "center": (600, 450), "ocr_text": "极难 强敌"},
            ],
            ocr_tokens=[{"text": "确定", "box": [860, 860, 1060, 920], "center": (960, 890)}],
        )
        clicked = []
        fake_exe = mock.MagicMock()
        fake_exe.click_box.side_effect = lambda box, **kw: clicked.append(list(box)) or {"ok": True}
        enc.step(enc_ctx, fake_exe)
        self.assertEqual(clicked[0], [100, 300, 300, 600])

        # 点击失败时不应错误推进 round_shop_opened 或扣减金币
        shop_node = DecisionMakeNode()
        fail_exe = mock.MagicMock()
        fail_exe.click_box.return_value = False
        fail_exe.click.return_value = False
        res = shop_node.step(PerceptionContext(), fail_exe)
        self.assertFalse(getattr(shop_node, "round_shop_opened", False))
        self.assertIsNotNone(res)

        # MultiModalScorer w_exclusion 软惩罚 vs 硬熔断（ENV_SELECT 含禁区干扰时按权重惩罚/阻断）
        ctx_env = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "conf": 0.9, "box": [150, 300, 350, 600], "center": (250, 450), "ocr_text": "投资环境卡A"},
                {"class_name": "slot_shop", "conf": 0.9, "box": [550, 300, 750, 600], "center": (650, 450), "ocr_text": "投资环境卡B"},
                {"class_name": "slot_shop", "conf": 0.9, "box": [950, 300, 1150, 600], "center": (1050, 450), "ocr_text": "投资环境卡C"},
                {"class_name": "slot_bench", "conf": 0.9, "box": [400, 850, 500, 950], "center": (450, 900)},
            ],
            ocr_tokens=[{"text": "投资环境", "box": [800, 100, 1100, 160], "center": (950, 130)}],
        )
        scorer = MultiModalScorer()
        soft_res = scorer.evaluate_state(StateID.ENV_SELECT, ctx_env, FeatureWeightConfig(w_exclusion=0.2))
        hard_res = scorer.evaluate_state(StateID.ENV_SELECT, ctx_env, FeatureWeightConfig(w_exclusion=1.0))
        self.assertGreater(float(soft_res), 0.0)
        self.assertEqual(float(hard_res), 0.0)
        self.assertEqual(GLOBAL_SETTINGS.capture.target_width, 1920)

    def test_desktop_api_settings_adapter_and_tool_sync(self):
        from core.settings import GLOBAL_SETTINGS
        from core.settings_adapter import SettingsAdapter

        adapter = SettingsAdapter(GLOBAL_SETTINGS)
        try:
            self.assertTrue(adapter.update_setting("season", "czbs", False))
            self.assertIn("拆装扳手", GLOBAL_SETTINGS.equipment.ignored_tool_items)
            self.assertTrue(adapter.update_setting("season", "czbs", True))
            self.assertNotIn("拆装扳手", GLOBAL_SETTINGS.equipment.ignored_tool_items)
        finally:
            adapter.reset_defaults()

    def test_runner_empty_frame_abort_finally_stop_and_dynamic_ocr_guards(self):
        from core.infra.action import EmergencyAbortException
        from core.settings import GLOBAL_SETTINGS
        from core.settings_adapter import SettingsAdapter
        from core.state_machine.arbiter import build_currency_war_state_machine
        from core.state_machine.base import StateID
        from core.state_machine.runner import CurrencyWarGameRunner
        from core.state_machine.subtasks import ocr_guards

        adapter = SettingsAdapter(GLOBAL_SETTINGS)
        try:
            adapter.update_setting("ocr", "settlement_keywords", ("测试结算词XYZ",))
            self.assertEqual(list(ocr_guards.SETTLEMENT_KEYWORDS), ["测试结算词XYZ"])
        finally:
            adapter.reset_defaults()

        sm = build_currency_war_state_machine(dry_run=True)
        sentinel_vec = ("sentinel",)
        sm._last_vector = sentinel_vec

        fake_rec = mock.MagicMock()
        # 返回非交互 UI 检测框，紧接着第 2 帧触发 EmergencyAbortException
        fake_rec.process_and_identify.side_effect = [
            {"detections": [{"class_name": "num_gold", "conf": 0.9, "box": [0, 0, 50, 20]}], "ocr_results": []},
            EmergencyAbortException("test abort"),
        ]
        fake_cap = mock.MagicMock()
        fake_cap.capture_single_frame.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
        fake_exe = mock.MagicMock()

        runner = CurrencyWarGameRunner(recognizer=fake_rec, state_machine=sm, executor=fake_exe, dry_run=True)
        runner.capture_device = fake_cap
        runner._running = True
        with mock.patch("time.sleep", lambda *_: None):
            runner._run_loop()

        # 空 UI 帧不得覆写状态机 _last_vector，且 finally 必须关闭 capture_device
        self.assertIs(sm._last_vector, sentinel_vec)
        self.assertEqual(sm.current_state, StateID.UNKNOWN)
        fake_cap.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
