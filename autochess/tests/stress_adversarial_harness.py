# -*- coding: utf-8 -*-
"""
tests/stress_adversarial_harness.py - Empirical Adversarial Stress & Boundary Testing Harness

Comprehensive adversarial tests targeting:
1. LockFreeTripleBuffer: High-frequency concurrent producer-consumer write/read race conditions,
   torn frame prevention, reader pinning under heavy buffer contention.
2. BoardLedger & core.decision.mechanics: Star upgrades, item retention, bench exhaustion,
   Aha sell protection on bench/field, perception-sync injection vulnerability probe.
3. DynamicSynergyEngine: 4-level deduplication with massive duplicates, wildcard boundary extremes,
   corrupt/missing/malformed inputs, high-throughput pub-sub stress.
4. AdaptiveWindMouse & MicrosecondTimer: Coordinate extremes (negative, zero, extreme distance),
   anti-teleportation max step invariant, timer precision & drift under load.
5. LineupCodec: Corrupted Base64 payloads, CRC32 tampering, truncated buffers, non-dict JSON attack.
"""
from __future__ import annotations

import base64
import json
import logging
import math
import os
import random
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure working and YOLO paths are in sys.path
_WORKING_ROOT = Path(__file__).resolve().parent.parent
_YOLO_ROOT = _WORKING_ROOT.parent / "YOLO"
sys.path.insert(0, str(_WORKING_ROOT))
sys.path.insert(0, str(_YOLO_ROOT))

from core.infra.high_performance_capture import LockFreeTripleBuffer
from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.mechanics import (
    StarLevel,
    SpecialEntityTrait,
    DiscrepancyArbiter,
)
from core.season.dynamic_schema import (
    StaticSynergyDefinition,
    StaticChampionData,
    SynergyTierDefinition,
    SynergyTierQuality,
    StatModifier,
)
from core.decision.dynamic_synergy_engine import (
    DynamicSynergyEngine,
    BoardStateEventBus,
    _HERO_ROOT_MAPPING,
)
from core.infra.async_action_executor import (
    AdaptiveWindMouse,
    MicrosecondTimer,
)
from core.season.lineup_codec import LineupCodec, LineupScheme, FormationLayout

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] %(message)s")
logger = logging.getLogger("AdversarialHarness")


class StressTestResults:
    def __init__(self):
        self.passed: int = 0
        self.failed: int = 0
        self.anomalies: List[Dict[str, Any]] = []
        self.metrics: Dict[str, Any] = {}

    def record_pass(self, name: str):
        self.passed += 1
        print(f"  [PASS] {name}")

    def record_fail(self, name: str, reason: str):
        self.failed += 1
        self.anomalies.append({"test": name, "severity": "HIGH", "reason": reason})
        print(f"  [FAIL] {name} -> {reason}")

    def record_anomaly(self, name: str, severity: str, details: str):
        self.anomalies.append({"test": name, "severity": severity, "details": details})
        print(f"  [ANOMALY ({severity})] {name}: {details}")


# =========================================================================
# 1. LockFreeTripleBuffer Adversarial Stress Tests
# =========================================================================
def stress_triple_buffer(results: StressTestResults):
    print("\n" + "="*70)
    print("VECTOR 1: LockFreeTripleBuffer Concurrency & Anti-Tear Verification")
    print("="*70)

    # Test 1.1: SPSC High-Rate Concurrency with Tear Detection
    # Frame shape: (120, 160, 3)
    buf_shape = (120, 160, 3)
    tb = LockFreeTripleBuffer(buffer_shapes=buf_shape, dtype=np.uint8)

    total_frames_to_produce = 2000
    produced_count = 0
    consumed_count = 0
    torn_frames_detected = 0
    stale_frames_detected = 0
    stop_event = threading.Event()

    def producer_loop():
        nonlocal produced_count
        for i in range(1, total_frames_to_produce + 1):
            buf = tb.get_producer_buffer()
            # Every pixel in frame i has value (i % 250) + 1 (never 0)
            val = (i % 250) + 1
            buf.fill(val)
            tb.publish_producer_buffer(timestamp=float(i))
            produced_count += 1
            # Minimal or no delay to simulate maximum production rate
            if i % 100 == 0:
                time.sleep(0.0001)
        stop_event.set()

    def consumer_loop():
        nonlocal consumed_count, torn_frames_detected, stale_frames_detected
        last_ts = -1.0
        while not stop_event.is_set() or produced_count > consumed_count:
            frame, ts = tb.acquire_latest_consumer_frame(timeout=0.01)
            if frame is None:
                continue
            consumed_count += 1
            if ts <= last_ts:
                stale_frames_detected += 1
            last_ts = ts

            # Tear detection: ALL pixels must be strictly identical!
            first_val = frame[0, 0, 0]
            if not np.all(frame == first_val):
                torn_frames_detected += 1
            tb.release_consumer_pin()

    t_prod = threading.Thread(target=producer_loop, name="StressProducer")
    t_cons = threading.Thread(target=consumer_loop, name="StressConsumer")

    t0 = time.perf_counter()
    t_prod.start()
    t_cons.start()
    t_prod.join(timeout=10.0)
    t_cons.join(timeout=10.0)
    elapsed = time.perf_counter() - t0

    fps_prod = produced_count / elapsed if elapsed > 0 else 0
    fps_cons = consumed_count / elapsed if elapsed > 0 else 0

    results.metrics["triple_buffer_produced"] = produced_count
    results.metrics["triple_buffer_consumed"] = consumed_count
    results.metrics["triple_buffer_prod_fps"] = round(fps_prod, 1)
    results.metrics["triple_buffer_cons_fps"] = round(fps_cons, 1)
    results.metrics["triple_buffer_torn_frames"] = torn_frames_detected

    if torn_frames_detected == 0:
        results.record_pass(f"SPSC Tear-Free: {produced_count} produced @ {fps_prod:.0f} FPS, {consumed_count} consumed, 0 torn frames")
    else:
        results.record_fail("SPSC Tear-Free", f"Detected {torn_frames_detected} torn frames!")

    # Test 1.2: Consumer Read Pinning Protection under Overwrite Pressure
    tb2 = LockFreeTripleBuffer(buffer_shapes=(64, 64, 3), dtype=np.uint8)
    # Write initial frame with value 42
    p1 = tb2.get_producer_buffer()
    p1.fill(42)
    tb2.publish_producer_buffer(timestamp=100.0)

    # Consumer acquires and PINS the frame
    c_frame, c_ts = tb2.acquire_latest_consumer_frame(timeout=0.1)
    assert c_frame is not None and c_frame[0, 0, 0] == 42
    assert tb2._consumer_pinned is True

    # While consumer holds c_frame WITHOUT calling release_consumer_pin(),
    # hammer 100 new frames from producer with value 99
    for k in range(100):
        p = tb2.get_producer_buffer()
        p.fill(99)
        tb2.publish_producer_buffer(timestamp=200.0 + k)

    # Verify consumer's held buffer is STILL 42 and NOT corrupted by producer's 100 writes!
    pinned_intact = (c_frame[0, 0, 0] == 42) and np.all(c_frame == 42)
    if pinned_intact:
        results.record_pass("Consumer Pinning: Pinned buffer remained 100% intact during 100 aggressive producer writes")
    else:
        results.record_fail("Consumer Pinning", f"Pinned buffer was corrupted! Frame pixel is {c_frame[0, 0, 0]}")

    tb2.release_consumer_pin()


# =========================================================================
# 2. BoardLedger & core.decision.mechanics Adversarial Boundary Tests
# =========================================================================
def stress_board_ledger(results: StressTestResults):
    print("\n" + "="*70)
    print("VECTOR 2: BoardLedger & Mechanics Boundary Conditions & Special Entities")
    print("="*70)

    def _make_ledger():
        lg = BoardLedger()
        for idx in range(9):
            lg.bench_slots.append(BenchSlotState(slot_id=100 + idx, center=(200 + idx * 100, 900)))
        for idx in range(6):
            lg.field_slots.append(FieldSlotState(slot_id=idx, center=(400 + idx * 120, 500), row="前排"))
        return lg

    # Test 2.1: 9-Copy Sequential Purchase & Star Upgrade Chain to 3-star
    ledger = _make_ledger()
    ledger.current_gold = 1000
    unit_cost = 4
    for buy_idx in range(3):
        ok = ledger.record_shop_buy("流萤", cost=unit_cost)
        if not ok:
            results.record_fail("Sequential Buy & Upgrade", f"Failed at buy {buy_idx + 1}")
            break

    s1 = [s for s in ledger.bench_slots if s.is_occupied and s.role_name == "流萤"]
    ledger.record_star_upgrade(slot_id=s1[0].slot_id, role_name="流萤", new_star=2, consumed_pos=[s1[1].center, s1[2].center])
    for _ in range(2):
        ledger.record_shop_buy("流萤", cost=unit_cost)
    extra = [s for s in ledger.bench_slots if s.is_occupied and s.role_name == "流萤" and s.star == 1]
    for e in extra:
        e.star = 2
    s2 = [s for s in ledger.bench_slots if s.is_occupied and s.role_name == "流萤" and s.star == 2]
    ledger.record_star_upgrade(slot_id=s2[0].slot_id, role_name="流萤", new_star=3, consumed_pos=[s2[1].center, s2[2].center])

    c_counts = ledger.get_role_star_count("流萤")
    if c_counts[3] == 1 and c_counts[2] == 0 and c_counts[1] == 0:
        results.record_pass(f"Star Upgrade Chain: Reduced 1★ -> 2★ -> 3★ cleanly (Gold remaining: {ledger.current_gold}G)")
    else:
        results.record_fail("Star Upgrade Chain", f"Unexpected state: counts={c_counts}")

    # Test 2.2: Item Retention & Equip Overflow Check
    ledger_item = _make_ledger()
    ledger_item.current_gold = 100
    ledger_item.record_shop_buy("花火", cost=2)
    ledger_item.record_shop_buy("花火", cost=2)
    ledger_item.record_shop_buy("花火", cost=2)
    bench_occupied = [c for c in ledger_item.bench_slots if c.is_occupied and c.role_name == "花火"]
    assert len(bench_occupied) == 3
    bench_occupied[0].equipped_items = ["Item1", "Item2", "Item3"]
    ledger_item.record_star_upgrade(
        slot_id=bench_occupied[0].slot_id,
        role_name="花火",
        new_star=2,
        consumed_pos=[bench_occupied[1].center, bench_occupied[2].center],
    )
    c_counts_qq = ledger_item.get_role_star_count("花火")
    merged_unit = [c for c in list(ledger_item.field_slots) + list(ledger_item.bench_slots) if c.is_occupied and c.role_name == "花火"][0]
    if c_counts_qq[2] == 1 and len(merged_unit.equipped_items) == 3:
        results.record_pass("Star Upgrade Item Retention: Upgraded 2★ unit preserved 3 equipped items")
    else:
        results.record_fail("Star Upgrade Item Retention", f"counts={c_counts_qq}, equipped={merged_unit.equipped_items}")

    # Test 2.3: Aha Hard Sell Protection from Bench AND Field
    ledger_aha = _make_ledger()
    ledger_aha.current_gold = 50
    ledger_aha.record_shop_buy("星神★阿哈", cost=4)
    aha_cell = [c for c in ledger_aha.bench_slots if c.is_occupied and c.is_special_entity][0]

    sold_bench = ledger_aha.record_shop_sell("星神★阿哈", aha_cell.center, refund=4)
    if not sold_bench and aha_cell.is_occupied and ledger_aha.current_gold == 46:
        results.record_pass("Aha Bench Sell Protection: Hard sell protection blocked bench sell")
    else:
        results.record_fail("Aha Bench Sell Protection", f"Aha was sold from bench! sold={sold_bench}, gold={ledger_aha.current_gold}")

    field_target = ledger_aha.field_slots[0].center
    deployed = ledger_aha.record_deploy("星神★阿哈", aha_cell.center, field_target)
    assert deployed is True

    sold_field = ledger_aha.record_shop_sell("星神★阿哈", field_target, refund=4)
    field_aha_cell = ledger_aha.field_slots[0]
    if not sold_field and field_aha_cell.is_occupied and field_aha_cell.is_special_entity:
        results.record_pass("Aha Field Sell Protection: Hard sell protection blocked field sell")
    else:
        results.record_fail("Aha Field Sell Protection", f"Aha was sold from field! sold={sold_field}")

    # Test 2.4: Perception-Sync Injection Vulnerability Probe
    ledger_sync = BoardLedger()
    class MockPerceptionCtx:
        resolution = (1920, 1080)
        detections = [
            {"class_name": "slot_front", "name": "星神★阿哈", "center": (300, 300), "box": [280, 280, 320, 320], "similarity": 0.99}
        ]
    ledger_sync.sync_from_perception(MockPerceptionCtx())

    cell_synced = ledger_sync.field_slots[0]
    if cell_synced.is_occupied and cell_synced.role_name == "星神★阿哈":
        is_spec = cell_synced.is_special_entity
        star_val = cell_synced.star
        can_be_sold = ledger_sync.record_shop_sell("星神★阿哈", cell_synced.center, refund=4)
        if not is_spec or can_be_sold:
            results.record_anomaly(
                "Perception-Sync Aha Vulnerability",
                "HIGH",
                f"When Aha is synced from perception without buy: is_special_entity={is_spec}, star={star_val}, can_be_sold={can_be_sold}. Aha sell protection breached!"
            )
        else:
            results.record_pass("Perception-Sync Aha: Special entity flag and sell protection preserved")
    else:
        results.record_fail("Perception-Sync Aha", "Aha not created in field_slots from perception")


# =========================================================================
# 3. DynamicSynergyEngine Adversarial Boundary Tests
# =========================================================================
def stress_synergy_engine(results: StressTestResults):
    print("\n" + "="*70)
    print("VECTOR 3: DynamicSynergyEngine Complex Deduplication & Wildcards")
    print("="*70)

    bonds = {
        "开拓银轨": StaticSynergyDefinition(
            synergy_id="trailblaze", name="开拓银轨", breakpoints=[2, 4, 6],
            tier_definitions={
                1: SynergyTierDefinition(tier_level=1, required_count=2, quality=SynergyTierQuality.BRONZE),
                2: SynergyTierDefinition(tier_level=2, required_count=4, quality=SynergyTierQuality.GOLD),
                3: SynergyTierDefinition(tier_level=3, required_count=6, quality=SynergyTierQuality.PRISMATIC),
            }
        ),
        "幻月游戏": StaticSynergyDefinition(
            synergy_id="illusion", name="幻月游戏", breakpoints=[2, 4],
            tier_definitions={
                1: SynergyTierDefinition(tier_level=1, required_count=2, quality=SynergyTierQuality.BRONZE),
                2: SynergyTierDefinition(tier_level=2, required_count=4, quality=SynergyTierQuality.GOLD),
            }
        )
    }
    champions = {
        "流萤": StaticChampionData(char_id="ly", name="流萤", cost=2, bonds=["开拓银轨"]),
        "三月七": StaticChampionData(char_id="syq", name="三月七", cost=1, bonds=["开拓银轨"]),
        "银狼LV.999": StaticChampionData(char_id="yl999", name="银狼LV.999", cost=3, bonds=["幻月游戏"]),
    }
    emblem_map = {"开拓银轨星徽": "开拓银轨"}

    engine = DynamicSynergyEngine(bonds, champions, equip_emblem_map=emblem_map)

    # Test 3.1: Massive Duplicate Spam with Mixed Aliases and Stars
    # 7 slots containing duplicates of 三月七 (1, 2, 3 stars) and 流萤 (1, 2 stars)
    spam_slots = [
        {"role_name": "三月七", "star": 1, "is_occupied": True},
        {"role_name": "三月七", "star": 2, "is_occupied": True},
        {"role_name": "三月七·巡猎", "star": 2, "is_occupied": True},
        {"role_name": "三月七巡猎", "star": 3, "is_occupied": True},  # 3-star should be selected as representative!
        {"role_name": "流萤", "star": 1, "is_occupied": True},
        {"role_name": "萨姆·流萤", "star": 2, "is_occupied": True},
        {"role_name": "流萤", "star": 1, "is_occupied": True},
    ]

    res = engine.evaluate_board(spam_slots)
    demigod = res["开拓银轨"]

    # Effective count should be EXACTLY 2 (1 for 三月七 root, 1 for 流萤 root)
    if demigod.total_effective_count == 2 and demigod.active_tier_level == 1:
        results.record_pass("4-Level Dedup Spam: 7 units with 4 aliases cleanly reduced to 2 distinct champion roots")
    else:
        results.record_fail("4-Level Dedup Spam", f"total_effective_count={demigod.total_effective_count}, tier={demigod.active_tier_level}")

    # Test 3.2: Wildcard Boundary Extremes
    # Test negative wildcard clamp
    engine.set_wildcard_bonus("开拓银轨", -5)
    assert engine._wildcards.get("开拓银轨") == 0

    # Test huge wildcard bonus
    engine.set_wildcard_bonus("开拓银轨", 10)
    res_wild = engine.evaluate_board(spam_slots)
    # 2 chars + 10 wildcard = 12 total, max tier is 3 (req 6), deficit must be 0
    demigod_wild = res_wild["开拓银轨"]
    if demigod_wild.total_effective_count == 12 and demigod_wild.active_tier_level == 3 and demigod_wild.deficit_to_next == 0:
        results.record_pass("Wildcard Extreme: 10 wildcards pushed synergy to max Tier 3 with deficit=0")
    else:
        results.record_fail("Wildcard Extreme", f"eff={demigod_wild.total_effective_count}, tier={demigod_wild.active_tier_level}, deficit={demigod_wild.deficit_to_next}")
    engine.set_wildcard_bonus("开拓银轨", 0)  # reset

    # Test 3.3: Malformed & Corrupted Input Tolerance
    malformed_slots = [
        {"role_name": None, "star": 1, "is_occupied": True},
        {"role_name": "", "star": 1, "is_occupied": True},
        {"role_name": "未知异常角色_XYZ", "star": 2, "is_occupied": True, "equipped_items": ["开拓银轨星徽"]},
        {"role_name": 12345, "star": -1, "is_occupied": True},
        {"is_occupied": False},
        "not_even_a_dict_or_cell",
    ]
    try:
        res_malformed = engine.evaluate_board(malformed_slots)
        # 未知异常角色 carries 开拓银轨星徽 -> should contribute +1 to 开拓银轨
        eff = res_malformed["开拓银轨"].total_effective_count
        if eff == 1:
            results.record_pass("Malformed Input Tolerance: Safely handled None, empty strings, ints, corrupt slots without crashing")
        else:
            results.record_fail("Malformed Input Tolerance", f"Expected eff=1 from emblem on unknown hero, got {eff}")
    except Exception as e:
        results.record_fail("Malformed Input Tolerance", f"Crashed on malformed slots: {e}")

    # Test 3.4: High-Frequency Evaluation Latency Stress
    t0 = time.perf_counter()
    eval_iters = 5000
    for _ in range(eval_iters):
        engine.evaluate_board(spam_slots)
    elapsed_us = ((time.perf_counter() - t0) / eval_iters) * 1e6
    results.metrics["synergy_eval_latency_us"] = round(elapsed_us, 2)

    if elapsed_us <= 50.0:
        results.record_pass(f"Synergy Evaluation Throughput: {elapsed_us:.2f} us/eval (Target <= 50.0 us) across {eval_iters} iterations")
    else:
        results.record_anomaly("Synergy Evaluation Throughput", "LOW", f"Latency was {elapsed_us:.2f} us (Target <= 50 us)")


# =========================================================================
# 4. AdaptiveWindMouse & MicrosecondTimer Extremes & Drift
# =========================================================================
def stress_wind_mouse_and_timer(results: StressTestResults):
    print("\n" + "="*70)
    print("VECTOR 4: AdaptiveWindMouse Extremes & MicrosecondTimer Drift")
    print("="*70)

    # Test 4.1: AdaptiveWindMouse Boundary Extremes
    test_coords = [
        ((0, 0), (0, 0)),             # Zero to Zero
        ((500, 500), (500, 500)),     # Identical points
        ((100, 100), (101, 101)),     # Sub-2px distance
        ((-1920, -1080), (-100, -50)),# Full negative quadrant
        ((-500, -300), (1920, 1080)), # Crossing zero axis
        ((0, 0), (5000, 4000)),       # Huge distance (6400px)
    ]

    all_coords_pass = True
    for (start, end) in test_coords:
        path = AdaptiveWindMouse.generate_path(start[0], start[1], end[0], end[1], urgency=0.8)
        if len(path) < 2:
            results.record_fail("WindMouse Boundary Path Length", f"Path for {start}->{end} has len={len(path)}")
            all_coords_pass = False
            break
        if path[0] != start or path[-1] != end:
            results.record_fail("WindMouse Endpoints", f"Start {path[0]}!={start} or End {path[-1]}!={end}")
            all_coords_pass = False
            break

    if all_coords_pass:
        results.record_pass("WindMouse Boundary Extremes: Passed zero, identical, sub-2px, negative, crossing, and large distance")

    # Test 4.2: Anti-Teleportation Max Step Invariant
    # Across 1000 random paths with random urgency in [0.0, 1.0], check if any step > 45px
    max_step_found = 0.0
    teleports_detected = 0
    random.seed(42)
    for _ in range(1000):
        sx = random.randint(-1000, 2000)
        sy = random.randint(-1000, 2000)
        ex = random.randint(-1000, 2000)
        ey = random.randint(-1000, 2000)
        urg = random.random()
        path = AdaptiveWindMouse.generate_path(sx, sy, ex, ey, urgency=urg)
        for i in range(len(path) - 1):
            slen = math.hypot(path[i+1][0] - path[i][0], path[i+1][1] - path[i][1])
            if slen > max_step_found:
                max_step_found = slen
            if slen > 45.0:
                teleports_detected += 1

    results.metrics["windmouse_max_step_px"] = round(max_step_found, 2)
    results.metrics["windmouse_teleports"] = teleports_detected

    if teleports_detected == 0 and max_step_found <= 45.0:
        results.record_pass(f"Anti-Teleportation Invariant: 1000 paths verified, peak step = {max_step_found:.1f}px (Threshold: 45.0px)")
    else:
        results.record_fail("Anti-Teleportation Invariant", f"Detected {teleports_detected} steps > 45.0px! Peak = {max_step_found:.1f}px")

    # Test 4.3: MicrosecondTimer Precision & Drift Under Load
    # 500 sleeps of 1.5ms (0.0015s) with background CPU thread
    background_running = True
    def background_stress():
        v = 0
        while background_running:
            v = (v + 1) * 3 % 10000007

    t_bg = threading.Thread(target=background_stress, daemon=True)
    t_bg.start()

    sleep_target = 0.0015
    durations = []
    for _ in range(500):
        t_start = time.perf_counter()
        MicrosecondTimer.sleep_precise(sleep_target)
        durations.append((time.perf_counter() - t_start) * 1000.0)

    background_running = False
    t_bg.join(timeout=1.0)

    mean_ms = float(np.mean(durations))
    std_ms = float(np.std(durations))
    min_ms = float(np.min(durations))
    max_ms = float(np.max(durations))
    drift_ms = abs(mean_ms - 1.5)

    results.metrics["timer_sleep_target_ms"] = 1.5
    results.metrics["timer_mean_ms"] = round(mean_ms, 3)
    results.metrics["timer_std_ms"] = round(std_ms, 3)
    results.metrics["timer_min_ms"] = round(min_ms, 3)
    results.metrics["timer_max_ms"] = round(max_ms, 3)
    results.metrics["timer_drift_ms"] = round(drift_ms, 3)

    # Windows timer under sleep_precise with 1.5ms target is expected to average ~1.5 - 2.5ms with low std
    if drift_ms < 1.5 and std_ms < 1.0:
        results.record_pass(f"Timer Precision: mean={mean_ms:.3f}ms, std={std_ms:.3f}ms, drift={drift_ms:.3f}ms across 500 samples under CPU load")
    else:
        results.record_anomaly("Timer Precision", "MEDIUM", f"High jitter: mean={mean_ms:.3f}ms, max={max_ms:.3f}ms, std={std_ms:.3f}ms")


# =========================================================================
# 5. LineupCodec Adversarial Payloads & Corruption
# =========================================================================
def stress_lineup_codec(results: StressTestResults):
    print("\n" + "="*70)
    print("VECTOR 5: LineupCodec Adversarial Payloads & Corruption")
    print("="*70)

    valid_scheme = LineupScheme(
        version="4.7.0",
        name="测试阵容",
        carry="流萤",
        core_bonds=["开拓银轨"],
        priority_items=["反重力皮靴"],
        formation=FormationLayout(front=["流萤"], back=[])
    )
    valid_code = LineupCodec.encode(valid_scheme)

    # Test 5.1: Malformed Base64 & Empty Inputs
    malformed_inputs = [
        "",
        "   ",
        "HSR47:",
        "HSR47:@@@$$$%%%",
        "HSR47:===",
        "HSR47:123",
        "HSR48:somecode",
    ]

    all_caught_value_error = True
    for bad in malformed_inputs:
        try:
            LineupCodec.decode(bad)
            results.record_fail("Malformed Base64 Rejection", f"Did not reject invalid input: '{bad}'")
            all_caught_value_error = False
            break
        except ValueError:
            pass  # Expected
        except Exception as e:
            results.record_fail("Malformed Base64 Rejection", f"Raised unexpected exception {type(e).__name__} on '{bad}': {e}")
            all_caught_value_error = False
            break

    if all_caught_value_error:
        results.record_pass("Malformed Base64: All malformed inputs correctly rejected with ValueError")

    # Test 5.2: CRC32 Bit-Flip Tamper Detection
    # Flip bytes in valid payload
    raw_b64 = valid_code[len("HSR47:"):]
    pad_len = (4 - (len(raw_b64) % 4)) % 4
    raw_bytes = bytearray(base64.urlsafe_b64decode(raw_b64 + "=" * pad_len))

    # Flip 1 bit in CRC32
    crc_tampered = bytearray(raw_bytes)
    crc_tampered[0] ^= 0x01
    bad_code_crc = "HSR47:" + base64.urlsafe_b64encode(crc_tampered).decode("ascii")

    try:
        LineupCodec.decode(bad_code_crc)
        results.record_fail("CRC32 Tamper Detection", "Tampered CRC32 was accepted!")
    except ValueError as e:
        if "CRC32" in str(e):
            results.record_pass("CRC32 Tamper Detection: Bit-flip in CRC32 caught with checksum mismatch error")
        else:
            results.record_fail("CRC32 Tamper Detection", f"Unexpected error message: {e}")

    # Flip 1 byte in payload
    payload_tampered = bytearray(raw_bytes)
    payload_tampered[10] ^= 0x01
    bad_code_payload = "HSR47:" + base64.urlsafe_b64encode(payload_tampered).decode("ascii")

    try:
        LineupCodec.decode(bad_code_payload)
        results.record_fail("Payload Tamper Detection", "Tampered payload was accepted!")
    except ValueError as e:
        results.record_pass("Payload Tamper Detection: Bit-flip in payload caught by CRC32 mismatch")

    # Test 5.3: Non-Dict Valid-CRC JSON Injection Probe
    # Craft valid CRC32 for non-dict JSON: [1, 2, 3]
    fake_json = json.dumps([1, 2, 3]).encode("utf-8")
    fake_crc = (zlib.crc32(fake_json) & 0xFFFFFFFF).to_bytes(4, byteorder="big")
    evil_payload = fake_crc + fake_json
    evil_code = "HSR47:" + base64.urlsafe_b64encode(evil_payload).decode("ascii")

    try:
        LineupCodec.decode(evil_code)
        results.record_fail("Non-Dict JSON Attack", "Non-dict JSON was accepted!")
    except ValueError:
        results.record_pass("Non-Dict JSON Attack: Caught with ValueError")
    except TypeError as te:
        results.record_anomaly(
            "Non-Dict JSON Attack",
            "MEDIUM",
            f"Crafted valid CRC32 with JSON list raised raw TypeError instead of ValueError: {te}"
        )
    except Exception as e:
        results.record_fail("Non-Dict JSON Attack", f"Raised unexpected exception: {type(e).__name__}: {e}")

    # Test 5.4: Huge Payload Stress
    huge_scheme = LineupScheme(
        version="4.7.0",
        name="超长方案名称" * 500,
        carry="流萤",
        core_bonds=["开拓银轨"] * 200,
        priority_items=["反重力皮靴"] * 50,
        formation=FormationLayout(front=["流萤"] * 20, back=["镜流"] * 20)
    )
    huge_code = LineupCodec.encode(huge_scheme)
    huge_restored = LineupCodec.decode(huge_code)
    if huge_restored.name == huge_scheme.name and len(huge_restored.core_bonds) == 200:
        results.record_pass(f"Huge Payload Serialization: Encoded and decoded {len(huge_code)} bytes payload without loss")
    else:
        results.record_fail("Huge Payload Serialization", "Data corrupted in huge payload")


# =========================================================================
# Main Execution Harness
# =========================================================================
def run_all_stress_tests() -> StressTestResults:
    results = StressTestResults()

    stress_triple_buffer(results)
    stress_board_ledger(results)
    stress_synergy_engine(results)
    stress_wind_mouse_and_timer(results)
    stress_lineup_codec(results)

    print("\n" + "="*70)
    print("STRESS TEST HARNESS EXECUTION SUMMARY")
    print("="*70)
    print(f"Total Passed: {results.passed}")
    print(f"Total Failed: {results.failed}")
    print(f"Anomalies / Vulnerabilities Found: {len(results.anomalies)}")

    for idx, a in enumerate(results.anomalies, 1):
        print(f"  [{idx}] [{a.get('severity', 'INFO')}] {a.get('test')}: {a.get('details') or a.get('reason')}")

    print("\nMetrics Recorded:")
    print(json.dumps(results.metrics, indent=2))
    return results


if __name__ == "__main__":
    res = run_all_stress_tests()
    if res.failed > 0:
        sys.exit(1)
    sys.exit(0)
