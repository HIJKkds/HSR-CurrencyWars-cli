# -*- coding: utf-8 -*-
"""
tests/test_forensic_dynamic_trace.py - Forensic Auditor Dynamic Tracing Suite

Independent verification of algorithmic authenticity across:
1. CustomWeightedDetectionLoss dynamic computation & gradient backprop
2. LockFreeTripleBuffer atomic pointer swap & memory pinning
3. BoardLedger & core.decision.mechanics star upgrades, item retention & Aha protection
4. LineupCodec CRC32 mathematical integrity & URL-safe Base64
5. MicrosecondTimer precision & Windows MMCSS resolution analysis
"""
import base64
import ctypes
import json
import math
import os
import sys
import threading
import time
import zlib
import numpy as np
import pytest
import torch
import torch.nn as nn

from training.train_weighted import CustomWeightedDetectionLoss
from core.infra.high_performance_capture import LockFreeTripleBuffer
from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.mechanics import (
    StarLevel,
    SpecialEntityTrait,
    DiscrepancyArbiter,
)
from core.season.lineup_codec import LineupCodec, LineupScheme, FormationLayout
from core.infra.async_action_executor import MicrosecondTimer, AdaptiveWindMouse


class MockDetectHead(nn.Module):
    def __init__(self, nc=10, reg_max=16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.stride = torch.tensor([8.0, 16.0, 32.0])


class MockDetectionModel(nn.Module):
    def __init__(self, nc=10, reg_max=16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        self.model = [None, MockDetectHead(nc, reg_max)]
        self.args = type("HypArgs", (), {
            "box": 7.5,
            "cls": 0.5,
            "dfl": 1.5,
        })()
        self.dummy_param = nn.Parameter(torch.zeros(1))


def test_forensic_custom_weighted_loss_computation_and_gradients():
    """Forensic Check 1: CustomWeightedDetectionLoss dynamically calculates loss and backward gradients."""
    model = MockDetectionModel(nc=10)
    
    # 1. Instantiate with specific penalty multipliers
    penalties = {0: 3.0, 7: 1.5, 8: 2.0}
    criterion = CustomWeightedDetectionLoss(
        model=model,
        penalty_multipliers=penalties,
        small_target_boost=1.3,
        focal_gamma=1.5,
    )
    
    # Verify class weights tensor
    weights = criterion.class_weights.squeeze()
    assert abs(weights.mean().item() - 1.0) < 1e-4
    assert weights[0].item() > weights[1].item()
    
    # 2. Build synthetic input batch and predictions
    batch_size = 2
    nc = 10
    # 3 strides with spatial dims: 80x80, 40x40, 20x20 => total anchors = 6400 + 1600 + 400 = 8400
    n_anchors = 8400
    feats = [
        torch.randn(batch_size, 64, 80, 80, requires_grad=True),
        torch.randn(batch_size, 64, 40, 40, requires_grad=True),
        torch.randn(batch_size, 64, 20, 20, requires_grad=True),
    ]
    boxes = torch.randn(batch_size, 64, n_anchors, requires_grad=True)
    scores = torch.randn(batch_size, nc, n_anchors, requires_grad=True)
    
    preds = {
        "feats": feats,
        "boxes": boxes,
        "scores": scores,
    }
    
    # Batch targets: 2 ground truth boxes in batch
    batch = {
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([0.0, 8.0]),  # class 0 (btn_battle, weight 3.0) and class 8 (slot_item, weight 2.0)
        "bboxes": torch.tensor([[0.5, 0.5, 0.02, 0.02], [0.3, 0.3, 0.05, 0.05]]),  # normalized xywh
    }
    
    # Forward pass
    assigned, loss, loss_items = criterion.get_assigned_targets_and_loss(preds, batch)
    
    # Loss must be a 3-element tensor: [box_loss, cls_loss, dfl_loss]
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == (3,)
    assert loss[1].item() > 0.0, f"Cls loss must be positive, got {loss[1].item()}"
    
    # Compute total loss and backpropagate
    total_loss = loss.sum()
    total_loss.backward()
    
    # Verify gradients actually flow into scores and boxes
    assert scores.grad is not None, "Gradients must flow to prediction scores"
    assert scores.grad.abs().sum().item() > 0.0, "Gradients must be non-zero"
    assert boxes.grad is not None, "Gradients must flow to prediction boxes"
    print(f"Dynamic loss computed: {loss.tolist()}, scores grad norm: {scores.grad.norm().item():.4f}")


def test_forensic_lock_free_triple_buffer_swapping_and_pinning():
    """Forensic Check 2: LockFreeTripleBuffer actually performs memory swaps and consumer pinning."""
    shape = (128, 128, 3)
    tb = LockFreeTripleBuffer(buffer_shapes=shape)
    
    p_idx_initial = tb._producer_idx
    r_idx_initial = tb._ready_idx
    c_idx_initial = tb._consumer_idx
    assert len({p_idx_initial, r_idx_initial, c_idx_initial}) == 3, "All 3 indices must be distinct"
    
    # Producer writes frame 1
    p_buf = tb.get_producer_buffer()
    p_buf[0, 0] = [10, 20, 30]
    tb.publish_producer_buffer(100.0)
    
    # After publish, producer index and ready index must have swapped
    assert tb._ready_idx == p_idx_initial, "Producer buffer must have moved to ready slot"
    assert tb._producer_idx == r_idx_initial, "Ready buffer must have moved to producer slot"
    
    # Consumer acquires frame 1
    frame, ts = tb.acquire_latest_consumer_frame(timeout=0.1)
    assert frame is not None
    assert np.array_equal(frame[0, 0], [10, 20, 30])
    assert ts == 100.0
    assert tb._consumer_pinned is True
    
    # While consumer is pinned, producer writes and publishes frame 2
    p_buf2 = tb.get_producer_buffer()
    p_buf2[0, 0] = [40, 50, 60]
    tb.publish_producer_buffer(200.0)
    
    # Pinned consumer frame must NOT be modified
    assert np.array_equal(frame[0, 0], [10, 20, 30]), "Pinned consumer buffer was corrupted by producer!"
    
    # Release pin
    tb.release_consumer_pin()
    assert tb._consumer_pinned is False
    
    # Now acquire latest frame, should see frame 2
    frame2, ts2 = tb.acquire_latest_consumer_frame(timeout=0.1)
    assert np.array_equal(frame2[0, 0], [40, 50, 60])
    assert ts2 == 200.0


def test_forensic_board_ledger_and_mechanics_mutations():
    """Forensic Check 3: BoardLedger mutates state, upgrades stars with item retention, and enforces Aha traits."""
    ledger = BoardLedger()
    for idx in range(9):
        ledger.bench_slots.append(BenchSlotState(slot_id=100 + idx, center=(200 + idx * 100, 900)))
    for idx in range(6):
        ledger.field_slots.append(FieldSlotState(slot_id=idx, center=(400 + idx * 120, 500), row="前排"))
    ledger.current_gold = 100

    # Purchase 3x 1-star (no auto 3-in-1 in BoardLedger; tracked independently until star upgrade)
    for _ in range(3):
        assert ledger.record_shop_buy("镜流", cost=4)
    assert ledger.get_role_star_count("镜流")[1] == 3
    assert ledger.can_upgrade("镜流") is True
    assert ledger.current_gold == 88

    # Equip an item on the first instance, then apply star upgrade consuming the other two
    jl_slots = [s for s in ledger.bench_slots if s.is_occupied and s.role_name == "镜流"]
    jl_slots[0].equipped_items.append("反重力皮靴")
    ledger.record_star_upgrade(
        slot_id=jl_slots[0].slot_id,
        role_name="镜流",
        new_star=2,
        consumed_pos=[jl_slots[1].center, jl_slots[2].center],
    )
    counts = ledger.get_role_star_count("镜流")
    assert counts[1] == 0, f"Expected 0 1-star, got {counts[1]}"
    assert counts[2] == 1, f"Expected 1 2-star, got {counts[2]}"

    star2_cell = next(c for c in list(ledger.field_slots) + list(ledger.bench_slots) if c.is_occupied and c.role_name == "镜流" and c.star == 2)
    assert "反重力皮靴" in star2_cell.equipped_items

    # DiscrepancyArbiter K=3 self-healing check
    arb = DiscrepancyArbiter(k_consecutive=3, conf_thresh=0.85)
    vis = {1: 0.95, 2: 0.05, 3: 0.0}
    assert arb.arbitrate("jl_1", 2, visual_probs=vis) == 2
    assert arb.arbitrate("jl_1", 2, visual_probs=vis) == 2
    assert arb.arbitrate("jl_1", 2, visual_probs=vis) == 1

    # Aha buy & sell protection
    assert ledger.record_shop_buy("星神★阿哈", cost=4) is True
    assert ledger.aha_present is True
    aha_cell = next(c for c in ledger.bench_slots if c.is_occupied and c.is_special_entity)
    assert aha_cell.star == int(StarLevel.NON_STAR)

    # Attempting to sell Aha must fail
    res = ledger.record_shop_sell("星神★阿哈", aha_cell.center, refund=4)
    assert res is False, "Aha must be protected from sell"
    assert aha_cell.is_occupied is True, "Aha must remain on board"


def test_forensic_lineup_codec_crc32_and_base64():
    """Forensic Check 4: LineupCodec computes mathematically authentic CRC32 and Base64."""
    scheme = LineupScheme(
        version="4.7.0",
        name="测试阵容",
        carry="流萤",
        core_bonds=["开拓银轨"],
        priority_items=["反重力皮靴"],
        early_encounter=["三月兔"],
        formation=FormationLayout(front=["流萤"], back=[]),
    )
    
    encoded = LineupCodec.encode(scheme)
    assert encoded.startswith("HSR47:")
    
    b64_part = encoded[len("HSR47:"):]
    pad_len = (4 - (len(b64_part) % 4)) % 4
    raw_payload = base64.urlsafe_b64decode(b64_part + "=" * pad_len)
    
    # First 4 bytes are CRC32 checksum
    stored_crc = int.from_bytes(raw_payload[:4], byteorder="big")
    raw_json_bytes = raw_payload[4:]
    computed_crc = zlib.crc32(raw_json_bytes) & 0xFFFFFFFF
    
    assert stored_crc == computed_crc, f"CRC32 mismatch: {stored_crc:#x} != {computed_crc:#x}"
    
    # Verify bit flip
    corrupted_payload = raw_payload[:4] + bytes([raw_payload[4] ^ 0xFF]) + raw_payload[5:]
    corrupted_b64 = "HSR47:" + base64.urlsafe_b64encode(corrupted_payload).decode("ascii").rstrip("=")
    with pytest.raises(ValueError, match="CRC32 校验和不匹配"):
        LineupCodec.decode(corrupted_b64)
