# -*- coding: utf-8 -*-
'''
tests/unit/test_flexible_scheduling_and_unstuck.py - 折中弹性调度架构回归验证：
1. 动作级熔断跳过（同动作连续空转 + A<->B 乒乓循环 + BidScheduler 顺延下一顺位）；
2. 战斗活跃动画零误触（frame_mad >= 6.0 / btn_auto_battle / 总伤害 特征）；
3. 渐进式 4 级安全脱困阶梯（L1 安全推进 -> L2 软阈值放行 -> L3 安全空白 -> L4 诊断冷却）；
4. 软一致性放行（核心格局稳定 + 微图标抖动 l1_diff=9）与首帧切屏拦截；
5. ui_keywords.yaml unstuck_recovery SSOT 与 Runner 集成。
'''
from __future__ import annotations

import time
import unittest

import numpy as np

from core.decision.board_ledger import BoardLedger, FieldSlotState, ItemSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.mechanics.bid_scheduler import ActionBid, ActionBidScheduler
from core.state_machine._runner.progress_watchdog import (
    ACTION_BREAKER_MIN_REPEATS,
    SOFT_CONFIDENCE_MAX,
    SOFT_CONFIDENCE_MIN,
    SUPPRESSION_TTL_S,
    UNSTUCK_L1_DELAY_S,
    UNSTUCK_L2_DELAY_S,
    UNSTUCK_L3_DELAY_S,
    UNSTUCK_L4_DELAY_S,
    ActionProgressWatchdog,
    compute_frame_mad,
    compute_frame_signature,
    find_safe_advance_target,
    load_unstuck_recovery_keywords,
)
from core.state_machine.arbiter import StarStateMachine
from core.state_machine.base import BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.runner import CurrencyWarGameRunner

_STATIC_FRAME = np.zeros((90, 160, 3), dtype=np.uint8)
_BRIGHT_FRAME = np.full((90, 160, 3), 220, dtype=np.uint8)

_KEYWORDS = {
    'safe_advance_keywords': ['确认选择', '确认', '确定', '继续', '下一步'],
    'forbidden_click_keywords': ['出售', '放弃对局', '退出对局', '设置', '购买经验', '刷新'],
    'active_battle_keywords': ['敌方行动中', '我方行动中', '行动中', '总伤害', '暴击'],
}


def _det(class_name: str, **kwargs):
    det = {'class_name': class_name}
    det.update(kwargs)
    return det


def _new_watchdog(**kwargs) -> ActionProgressWatchdog:
    kwargs.setdefault('ui_keywords', _KEYWORDS)
    return ActionProgressWatchdog(**kwargs)


def _feed_static(watchdog: ActionProgressWatchdog, ts: float, **kwargs):
    return watchdog.record_frame(_STATIC_FRAME, kwargs.pop('detections', []), ts=ts, **kwargs)


class TestActionCircuitBreaker(unittest.TestCase):
    '''动作级熔断：连续空转 + 乒乓循环 + 调度顺延。'''

    @staticmethod
    def _trip_same_action(watchdog: ActionProgressWatchdog, action_type='equip_item', ts0=1000.0):
        ts = ts0
        for _ in range(ACTION_BREAKER_MIN_REPEATS):
            _feed_static(watchdog, ts, state_id=StateID.COMBAT)
            watchdog.record_action(StateID.COMBAT, action_type, target_sig='item_A', ts=ts)
            ts += 0.5
        _feed_static(watchdog, ts, state_id=StateID.COMBAT)
        return ts

    def test_repeated_ineffective_action_is_suppressed(self):
        watchdog = _new_watchdog()
        ts = self._trip_same_action(watchdog)
        self.assertIn('equip_item', watchdog.get_suppressed_actions(ts=ts))
        # 15s TTL 到期后自动恢复
        self.assertNotIn('equip_item', watchdog.get_suppressed_actions(ts=ts + SUPPRESSION_TTL_S + 1.0))

    def test_visual_change_clears_suppression(self):
        watchdog = _new_watchdog()
        ts = self._trip_same_action(watchdog)
        self.assertIn('equip_item', watchdog.get_suppressed_actions(ts=ts))
        watchdog.record_frame(_BRIGHT_FRAME, [], ts=ts + 0.2, state_id=StateID.COMBAT)
        self.assertNotIn('equip_item', watchdog.get_suppressed_actions(ts=ts + 0.3))

    def test_state_change_clears_suppression(self):
        watchdog = _new_watchdog()
        ts = self._trip_same_action(watchdog)
        self.assertIn('equip_item', watchdog.get_suppressed_actions(ts=ts))
        watchdog.record_frame(_STATIC_FRAME, [], ts=ts + 0.2, state_id=StateID.SHOP_DECISION)
        self.assertNotIn('equip_item', watchdog.get_suppressed_actions(ts=ts + 0.3))

    def test_scheduler_skips_suppressed_tier_and_advances(self):
        scheduler = ActionBidScheduler()
        scheduler.register_tier(
            'equip', 5.2,
            lambda _ctx: ActionBid(tier=5.2, action_type='equip_item', payload={'role_name': 'A'}),
        )
        scheduler.register_tier(
            'combat_ready', 7.0,
            lambda _ctx: ActionBid(tier=7.0, action_type='combat_started', payload={'reason': 'go'}),
        )
        normal = scheduler.evaluate({})
        self.assertEqual(normal.action_type, 'equip_item')

        skipped = scheduler.evaluate({}, suppressed_actions={'equip_item'})
        self.assertEqual(skipped.action_type, 'combat_started')
        self.assertEqual(scheduler.last_suppressed_skips, ['equip_item'])

        # select 别名保持同一语义（向后兼容）
        alias = scheduler.select({}, suppressed_actions={'equip_item'})
        self.assertEqual(alias.action_type, 'combat_started')

        # 全部 Tier 被熔断时回退默认动作而不是抛异常
        idle = scheduler.evaluate_to_dict({}, suppressed_actions={'equip_item', 'combat_started'})
        self.assertEqual(idle.get('action_type'), 'idle')

    def test_pingpong_loop_is_suppressed(self):
        watchdog = _new_watchdog()
        ts = 2000.0
        for action, target in (
            ('unit_row_adjust', 'A'),
            ('unit_row_swap', 'B'),
            ('unit_row_adjust', 'A'),
        ):
            _feed_static(watchdog, ts, state_id=StateID.COMBAT)
            watchdog.record_action(StateID.COMBAT, action, target_sig=target, ts=ts)
            ts += 0.4
        _feed_static(watchdog, ts, state_id=StateID.COMBAT)
        suppressed = watchdog.get_suppressed_actions(ts=ts)
        self.assertIn('unit_row_adjust', suppressed)
        self.assertIn('unit_row_swap', suppressed)

        scheduler = ActionBidScheduler()
        scheduler.register_tier(
            'row_adjust', 4.2,
            lambda _ctx: ActionBid(tier=4.2, action_type='unit_row_adjust', payload={'role_name': 'A'}),
        )
        scheduler.register_tier(
            'combat_ready', 7.0,
            lambda _ctx: ActionBid(tier=7.0, action_type='combat_started'),
        )
        self.assertEqual(
            scheduler.evaluate({}, suppressed_actions=suppressed).action_type,
            'combat_started',
        )

    def test_effective_actions_never_trip_breaker(self):
        watchdog = _new_watchdog()
        ts = 3000.0
        for i in range(4):
            frame = _STATIC_FRAME if i % 2 == 0 else _BRIGHT_FRAME
            watchdog.record_frame(frame, [], ts=ts, state_id=StateID.COMBAT)
            watchdog.record_action(StateID.COMBAT, 'equip_item', target_sig='item_A', ts=ts)
            ts += 0.5
        watchdog.record_frame(_STATIC_FRAME, [], ts=ts, state_id=StateID.COMBAT)
        self.assertNotIn('equip_item', watchdog.get_suppressed_actions(ts=ts))

    def test_combat_bid_rules_reads_ctx_suppression_and_logs(self):
        def _scenario():
            pe = CurrencyWarPolicyEngine()
            em = EquipmentManager(policy_engine=pe)
            ledger = BoardLedger(policy_engine=pe, equipment_mgr=em)
            ledger.round_num = 2
            ledger.current_gold = 10
            ledger.current_pop = 1
            ledger.max_capacity = 1
            ledger.round_shop_opened = True
            ledger.field_slots.append(
                FieldSlotState(slot_id=0, role_name='千冶·刃', is_occupied=True, center=(500, 450), row='前排')
            )
            ledger.unassigned_items = [ItemSlotState(slot_id=1, item_name='胜利之旗', center=(1600, 300))]
            ctx = PerceptionContext(
                resolution=(1920, 1080),
                detections=[
                    {'class_name': 'btn_battle', 'box': [1650, 920, 1850, 1000], 'center': (1750, 960), 'ocr_text': '出战'}
                ],
            )
            return pe, em, ledger, ctx

        pe, em, ledger, ctx = _scenario()
        normal = pe.evaluate_combat_action_bidding(ledger, ctx, em)
        self.assertEqual(normal.get('action_type'), 'equip_item')

        pe2, em2, ledger2, ctx2 = _scenario()
        ctx2.extra_info['suppressed_actions'] = {'equip_item'}
        with self.assertLogs('CombatBidRules', level='INFO') as captured:
            suppressed = pe2.evaluate_combat_action_bidding(ledger2, ctx2, em2)
        self.assertEqual(suppressed.get('action_type'), 'combat_started')
        self.assertTrue(any('动作熔断跳过' in line for line in captured.output))


class TestBattleAnimationSafety(unittest.TestCase):
    '''战斗活跃动画期即使长时间 UNKNOWN 也绝不触发任何脱困点击。'''

    def test_high_frame_mad_blocks_unstuck(self):
        watchdog = _new_watchdog()
        ts = 4000.0
        watchdog.record_frame(_STATIC_FRAME, [], ts=ts, state_id=StateID.UNKNOWN)
        ts += 0.5
        for i in range(40):
            frame = _BRIGHT_FRAME if i % 2 == 0 else _STATIC_FRAME
            observation = watchdog.record_frame(frame, [], ts=ts, state_id=StateID.UNKNOWN)
            if i > 0:
                self.assertTrue(observation.is_active_battle)
            self.assertIsNone(watchdog.plan_unstuck(ts=ts, state_id=StateID.UNKNOWN))
            ts += 0.5
        self.assertGreater(ts - 4000.0, UNSTUCK_L4_DELAY_S)

    def test_frame_mad_threshold_classification(self):
        prev = compute_frame_signature(_STATIC_FRAME, [])
        cur = compute_frame_signature(_BRIGHT_FRAME, [])
        self.assertGreaterEqual(compute_frame_mad(prev, cur), 6.0)
        same = compute_frame_signature(_STATIC_FRAME, [])
        self.assertLess(compute_frame_mad(prev, same), 3.5)

    def test_auto_battle_detection_blocks_unstuck_on_static_frame(self):
        watchdog = _new_watchdog()
        ts = 5000.0
        for i in range(40):
            observation = watchdog.record_frame(
                _STATIC_FRAME,
                [_det('btn_auto_battle')],
                ts=ts,
                state_id=StateID.UNKNOWN,
            )
            self.assertTrue(observation.is_active_battle)
            self.assertIsNone(watchdog.plan_unstuck(ts=ts, state_id=StateID.UNKNOWN))
            ts += 0.5

    def test_damage_ocr_keyword_blocks_unstuck_on_static_frame(self):
        watchdog = _new_watchdog()
        ts = 6000.0
        tokens = [{'text': '总伤害', 'center': (960, 60)}]
        for i in range(40):
            observation = watchdog.record_frame(
                _STATIC_FRAME,
                [],
                ts=ts,
                state_id=StateID.UNKNOWN,
                ocr_tokens=tokens,
            )
            self.assertTrue(observation.is_active_battle)
            self.assertIsNone(watchdog.plan_unstuck(ts=ts, state_id=StateID.UNKNOWN))
            ts += 0.5


class TestProgressiveUnstuckPlanner(unittest.TestCase):
    '''渐进式 4 级脱困阶梯与归零重置。'''

    _SAFE_DETS = [_det('btn_battle', box=[100, 100, 200, 200], center=(150, 150), ocr_text='确认')]
    _BREAKDOWNS = {
        'combat': {'confidence': 0.42},
        'lobby': {'confidence': 0.48},
        'settlement': {'confidence': 0.45},
    }
    _AVAILABLE = {StateID.COMBAT, StateID.LOBBY, StateID.SETTLEMENT}

    def _drive(self, watchdog, ts, **kwargs):
        return watchdog.record_frame(_STATIC_FRAME, kwargs.pop('detections', []), ts=ts, **kwargs)

    def test_full_ladder_and_reset_on_frame_change(self):
        watchdog = _new_watchdog()
        self._drive(watchdog, 1000.0, state_id=StateID.UNKNOWN)
        self._drive(watchdog, 1005.5, state_id=StateID.UNKNOWN)
        self.assertIsNone(watchdog.plan_unstuck(ts=1005.6, state_id=StateID.UNKNOWN))

        # L1: 安全推进按钮 OCR 点击
        self._drive(watchdog, 1006.2, state_id=StateID.UNKNOWN, detections=self._SAFE_DETS)
        plan1 = watchdog.plan_unstuck(ts=1006.3, state_id=StateID.UNKNOWN)
        self.assertIsNotNone(plan1)
        self.assertEqual(plan1.level, 1)
        self.assertEqual(plan1.action, 'scan_safe_button')
        self.assertIn('确认', plan1.target.get('text'))

        # L2: 软阈值状态放行，且坚决排除 LOBBY
        self._drive(
            watchdog, 1010.2, state_id=StateID.UNKNOWN,
            arbiter_breakdowns=self._BREAKDOWNS,
            available_states=self._AVAILABLE,
        )
        plan2 = watchdog.plan_unstuck(ts=1010.3, state_id=StateID.UNKNOWN)
        self.assertIsNotNone(plan2)
        self.assertEqual(plan2.level, 2)
        self.assertEqual(plan2.action, 'soft_state_fallback')
        self.assertNotEqual(plan2.target.get('state'), 'lobby')
        self.assertGreaterEqual(plan2.target.get('confidence'), SOFT_CONFIDENCE_MIN)
        self.assertLess(plan2.target.get('confidence'), SOFT_CONFIDENCE_MAX)

        # L3: 安全空白点
        self._drive(watchdog, 1014.2, state_id=StateID.UNKNOWN)
        plan3 = watchdog.plan_unstuck(ts=1014.3, state_id=StateID.UNKNOWN)
        self.assertIsNotNone(plan3)
        self.assertEqual(plan3.level, 3)
        self.assertEqual(plan3.action, 'click_safe_blank')
        self.assertEqual(tuple(plan3.target.get('ratio')), (0.08, 0.88))

        # L4: 诊断快照 + 15s 冷却
        self._drive(watchdog, 1020.2, state_id=StateID.UNKNOWN)
        plan4 = watchdog.plan_unstuck(ts=1020.3, state_id=StateID.UNKNOWN)
        self.assertIsNotNone(plan4)
        self.assertEqual(plan4.level, 4)
        self.assertEqual(plan4.action, 'save_diagnostic_and_cooldown')
        self.assertGreaterEqual(plan4.cooldown_s, 15.0)
        self.assertIsNone(watchdog.plan_unstuck(ts=1021.0, state_id=StateID.UNKNOWN))

        # 画面显著变化 -> 阶梯立即归零，冷却结束后可重新从 L1 开始
        watchdog.record_frame(_BRIGHT_FRAME, [], ts=1030.0, state_id=StateID.UNKNOWN)
        self.assertIsNone(watchdog.plan_unstuck(ts=1030.1, state_id=StateID.UNKNOWN))
        self._drive(watchdog, 1036.5, state_id=StateID.UNKNOWN, detections=self._SAFE_DETS)
        self._drive(watchdog, 1037.2, state_id=StateID.UNKNOWN, detections=self._SAFE_DETS)
        self._drive(watchdog, 1043.5, state_id=StateID.UNKNOWN, detections=self._SAFE_DETS)
        plan_again = watchdog.plan_unstuck(ts=1043.6, state_id=StateID.UNKNOWN)
        self.assertIsNotNone(plan_again)
        self.assertEqual(plan_again.level, 1)

    def test_each_level_fires_only_once(self):
        watchdog = _new_watchdog()
        self._drive(watchdog, 1100.0, state_id=StateID.UNKNOWN)
        self._drive(watchdog, 1114.2, state_id=StateID.UNKNOWN)
        first = watchdog.plan_unstuck(ts=1114.3, state_id=StateID.UNKNOWN)
        self.assertEqual(first.level, 3)
        self.assertIsNone(watchdog.plan_unstuck(ts=1114.4, state_id=StateID.UNKNOWN))

    def test_l2_requires_soft_confidence_band(self):
        watchdog = _new_watchdog()
        self._drive(watchdog, 1200.0, state_id=StateID.UNKNOWN)
        self._drive(
            watchdog, 1210.2, state_id=StateID.UNKNOWN,
            arbiter_breakdowns={'combat': {'confidence': 0.62}, 'lobby': {'confidence': 0.20}},
            available_states=self._AVAILABLE,
        )
        self.assertIsNone(watchdog.plan_unstuck(ts=1210.3, state_id=StateID.UNKNOWN))

    def test_lobby_and_settlement_never_unstuck(self):
        for state in (StateID.LOBBY, StateID.SETTLEMENT):
            with self.subTest(state=state):
                watchdog = _new_watchdog()
                self._drive(watchdog, 1300.0, state_id=state)
                self._drive(watchdog, 1325.0, state_id=state, detections=self._SAFE_DETS)
                self.assertIsNone(watchdog.plan_unstuck(ts=1325.1, state_id=state))

    def test_non_unknown_static_requires_in_progress_idle_streak(self):
        watchdog = _new_watchdog()
        ts = 1400.0
        for _ in range(10):
            self._drive(watchdog, ts, state_id=StateID.COMBAT)
            ts += 2.0
        # 正常 COMBAT 静止但没有任何空转动作时，绝不脱困
        self.assertIsNone(watchdog.plan_unstuck(ts=ts, state_id=StateID.COMBAT))
        # 连续 3 次空转动作（画面无变化）后允许进入连续无进展静止态脱困
        for _ in range(ACTION_BREAKER_MIN_REPEATS):
            self._drive(watchdog, ts, state_id=StateID.COMBAT)
            watchdog.record_action(StateID.COMBAT, 'equip_item', target_sig='item_A', ts=ts)
            ts += 0.5
        self._drive(watchdog, ts, state_id=StateID.COMBAT)
        plan = watchdog.plan_unstuck(ts=ts + 0.1, state_id=StateID.COMBAT)
        self.assertIsNotNone(plan)

    def test_forbidden_text_never_clicked(self):
        forbidden_dets = [_det('btn_battle', box=[100, 100, 200, 200], center=(150, 150), ocr_text='确认出售')]
        target = find_safe_advance_target(
            forbidden_dets, [], (1920, 1080),
            _KEYWORDS['safe_advance_keywords'],
            _KEYWORDS['forbidden_click_keywords'],
            _KEYWORDS['active_battle_keywords'],
        )
        self.assertIsNone(target)

    def test_bottom_center_band_ocr_is_scanned(self):
        tokens = [
            {'text': '下一步', 'center': (960, 900), 'box': [900, 870, 1020, 930]},
            {'text': '下一步', 'center': (200, 200), 'box': [150, 170, 250, 230]},
        ]
        target = find_safe_advance_target(
            [], tokens, (1920, 1080),
            _KEYWORDS['safe_advance_keywords'],
            _KEYWORDS['forbidden_click_keywords'],
            _KEYWORDS['active_battle_keywords'],
        )
        self.assertIsNotNone(target)
        self.assertEqual(target.get('kind'), 'ocr_token')
        self.assertEqual(target.get('text'), '下一步')


class _FixedConfidenceNode(BaseStateNode):
    def __init__(self, state_id, conf_key):
        super().__init__()
        self.state_id = state_id
        self.conf_key = conf_key

    def evaluate_confidence(self, ctx):
        return float(ctx.extra_info.get(self.conf_key, 0.0)), {}


def _dets_from_counts(counts):
    dets = []
    for class_name, count in counts.items():
        dets.extend({'class_name': class_name} for _ in range(int(count)))
    return dets


class TestSoftConsistencyPass(unittest.TestCase):
    '''arbiter 软一致性放行：核心格局稳定 + 微图标抖动，首帧切屏仍严格拦截。'''

    def _new_sm(self):
        sm = StarStateMachine(dry_run=True)
        sm.register_node(_FixedConfidenceNode(StateID.COMBAT, 'conf_combat'))
        sm.register_node(_FixedConfidenceNode(StateID.SHOP_DECISION, 'conf_shop'))
        return sm

    @staticmethod
    def _ctx(counts, **extra):
        return PerceptionContext(detections=_dets_from_counts(counts), extra_info=dict(extra))

    _STABLE_CORE = {
        'btn_battle': 2, 'btn_refresh': 1, 'btn_buy_exp': 1, 'slot_shop': 2,
        'slot_bench': 1, 'num_gold': 3, 'drop_mineral': 1, 'num_hp': 1,
    }
    _JITTER_CORE = {
        'btn_battle': 2, 'btn_refresh': 1, 'btn_buy_exp': 1, 'slot_shop': 2,
        'slot_bench': 6, 'num_gold': 5, 'drop_mineral': 2, 'num_hp': 2,
    }

    def test_core_layout_stable_passes_despite_l1_diff_9(self):
        sm = self._new_sm()
        first = self._ctx(self._STABLE_CORE, conf_combat=0.92)
        self.assertEqual(sm.decide(first, enforce_consistency=True)[0], StateID.COMBAT)

        second = self._ctx(self._JITTER_CORE, conf_combat=0.92)
        sid, node, score, _ = sm.decide(second, enforce_consistency=True)
        self.assertEqual(second.extra_info.get('frame_l1_diff'), 9)
        self.assertEqual(second.extra_info.get('frame_core_layout_diff'), 0)
        self.assertEqual(sid, StateID.COMBAT)
        self.assertIsNotNone(node)
        self.assertGreaterEqual(score, 0.85)
        self.assertEqual(sm._inconsistent_streak, 0)
        self.assertTrue(second.extra_info.get('is_layout_stable'))
        self.assertIn('combat', sm.last_breakdowns)
        self.assertAlmostEqual(sm.last_breakdowns['combat']['confidence'], 0.92)

    def test_core_layout_shift_still_blocked(self):
        sm = self._new_sm()
        base = self._ctx(self._STABLE_CORE, conf_combat=0.92)
        self.assertEqual(sm.decide(base, enforce_consistency=True)[0], StateID.COMBAT)

        shifted = dict(self._JITTER_CORE)
        shifted['btn_battle'] = 4
        shifted['slot_shop'] = 3
        ctx = self._ctx(shifted, conf_combat=0.92)
        sid, _, _, _ = sm.decide(ctx, enforce_consistency=True)
        self.assertGreaterEqual(ctx.extra_info.get('frame_core_layout_diff'), 2)
        self.assertEqual(sid, StateID.UNKNOWN)

    def test_first_frame_of_new_screen_still_blocked(self):
        sm = self._new_sm()
        for _ in range(2):
            ctx = self._ctx(self._STABLE_CORE, conf_combat=0.92)
            self.assertEqual(sm.decide(ctx, enforce_consistency=True)[0], StateID.COMBAT)

        switched = {
            'slot_shop': 6, 'slot_bench': 9, 'num_gold': 9,
        }
        ctx_new = self._ctx(switched, conf_combat=0.0, conf_shop=0.95)
        sid, _, _, _ = sm.decide(ctx_new, enforce_consistency=True)
        self.assertEqual(sm._same_candidate_streak, 1)
        self.assertGreater(ctx_new.extra_info.get('frame_l1_diff', 0), 1)
        self.assertEqual(sid, StateID.UNKNOWN)

    def test_breakdowns_survive_without_changing_decide_signature(self):
        sm = self._new_sm()
        ctx = self._ctx(self._STABLE_CORE, conf_combat=0.8)
        result = sm.decide(ctx, enforce_consistency=False)
        self.assertEqual(len(result), 4)
        self.assertIn('combat', sm.last_breakdowns)
        stepped = sm.step(ctx, None)
        self.assertTrue(stepped.success)
        self.assertIn('combat', sm.last_breakdowns)


class TestUnstuckConfigAndRunnerIntegration(unittest.TestCase):
    '''SSOT 词典与 Runner 主循环集成。'''

    def test_ui_keywords_unstuck_recovery_section(self):
        from core.season.repository import get_data_repository

        section = get_data_repository().get_ui_keywords('unstuck_recovery')
        self.assertIsInstance(section, dict)
        self.assertEqual(
            list(section.get('safe_advance_keywords')),
            ['确认选择', '确认', '确定', '点击空白处继续', '点击继续', '空白处继续',
             '继续', '开启', '领取', '下一页', '关闭', '返回', '离开', '跳过'],
        )
        self.assertEqual(
            list(section.get('forbidden_click_keywords')),
            ['出售', '放弃对局', '退出对局', '设置', '购买经验', '刷新'],
        )
        self.assertEqual(
            list(section.get('active_battle_keywords')),
            ['敌方行动中', '我方行动中', '行动中', '总伤害', '暴击'],
        )
        loaded = load_unstuck_recovery_keywords()
        self.assertIn('确认选择', loaded.get('safe_advance_keywords', ()))

    def test_runner_exposes_watchdog_and_resets_on_new_match(self):
        runner = CurrencyWarGameRunner(dry_run=True)
        self.assertIsInstance(runner.progress_watchdog, ActionProgressWatchdog)
        runner.progress_watchdog.breaker._suppress('equip_item', time.monotonic())
        self.assertIn('equip_item', runner.progress_watchdog.get_suppressed_actions())
        runner._reset_runtime_for_new_match()
        self.assertEqual(runner.progress_watchdog.get_suppressed_actions(), set())

    def test_runner_writes_suppressed_actions_into_ctx(self):
        runner = CurrencyWarGameRunner(dry_run=True)
        runner.progress_watchdog.breaker._suppress('unit_row_adjust', time.monotonic())
        ctx = PerceptionContext(
            frame=_STATIC_FRAME,
            detections=[_det('num_gold', extracted_value=10)],
            resolution=(1920, 1080),
        )
        runner._observe_progress_watchdog(ctx)
        self.assertEqual(ctx.extra_info.get('suppressed_actions'), ['unit_row_adjust'])


if __name__ == '__main__':
    unittest.main()
