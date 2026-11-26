# -*- coding: utf-8 -*-
"""
tests/unit/test_m2_gui_and_tooling.py - Milestone 2 GUI 桥接与数据闭环工具回归测试
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_engine_service_dual_status_and_hp_from_match_state():
    from api.engine_service import EngineService
    from api.event_bus import EventBus
    from api.game_detector import GameProcessDetector
    from api.season_service import SeasonDataService
    from core.state_machine.match_state import GLOBAL_MATCH_STATE

    bus = EventBus()
    captured_states = []
    bus.add_hook("engine.state", lambda evt: captured_states.append(evt["data"]))

    svc = EngineService(
        event_bus=bus,
        game_detector=GameProcessDetector(event_bus=bus),
        season_service=SeasonDataService(),
    )

    # 1. 新格式（CurrencyWarGameRunner 真实发送字典）
    svc._on_runner_status_change(
        {
            "tick": 12,
            "current_state": "shop",
            "main_bond": "幻月游戏",
            "last_action_desc": "购买银狼LV.999",
            "gold": 42,
        }
    )
    assert "购买银狼LV.999" in svc.get_match_state().action_hint
    assert "幻月游戏" in svc.get_match_state().action_hint
    assert svc.get_match_state().gold == 42

    # 2. HP 读取自 GLOBAL_MATCH_STATE.hp，gold/pop 读取自真实 board_ledger 字段
    old_hp = GLOBAL_MATCH_STATE.hp
    try:
        GLOBAL_MATCH_STATE.hp = 63
        fake_ledger = SimpleNamespace(
            current_gold=34,
            current_pop=6,
            streak=2,
            field_slots=[],
            bench_slots=[],
        )
        svc._runner = SimpleNamespace(board_ledger=fake_ledger, policy_engine=None)
        svc._on_runner_state_change("shop")
    finally:
        GLOBAL_MATCH_STATE.hp = old_hp

    assert captured_states[-1]["hp"] == 63
    assert captured_states[-1]["gold"] == 34
    assert captured_states[-1]["level"] == 6
    assert captured_states[-1]["streak"] == 2


def test_crop_snapshots_slots_includes_15_class_new_slots():
    from tools import crop_snapshots_slots as css

    assert css.TARGET_CLASSES[12] == "slot_partner"
    assert css.TARGET_CLASSES[14] == "slot_special_shop"


def test_export_label_studio_to_yolo15(tmp_path: Path):
    import importlib.util
    import cv2

    script_path = Path(__file__).resolve().parents[2] / "tools" / "dataset" / "export_label_studio_to_yolo15.py"
    spec = importlib.util.spec_from_file_location("export_label_studio_to_yolo15", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    YOLO15_CLASS_NAMES = mod.YOLO15_CLASS_NAMES
    export_dataset = mod.export_dataset

    assert len(YOLO15_CLASS_NAMES) == 15
    assert YOLO15_CLASS_NAMES[10] == "num_hp"
    assert YOLO15_CLASS_NAMES[14] == "slot_special_shop"

    img_dir = tmp_path / "raw_imgs"
    img_dir.mkdir()
    img1 = img_dir / "frame_01.png"
    img2 = img_dir / "frame_02.png"
    blank = np.zeros((100, 200, 3), dtype=np.uint8)
    cv2.imencode(".png", blank)[1].tofile(str(img1))
    cv2.imencode(".png", blank)[1].tofile(str(img2))

    ls_tasks = [
        {
            "data": {"image": "/data/local-files/?d=frame_01.png"},
            "annotations": [
                {
                    "result": [
                        {
                            "type": "rectanglelabels",
                            "value": {
                                "x": 10.0,
                                "y": 20.0,
                                "width": 30.0,
                                "height": 40.0,
                                "rectanglelabels": ["num_hp"],
                            },
                        },
                        {
                            "type": "rectanglelabels",
                            "value": {
                                "x": 50.0,
                                "y": 10.0,
                                "width": 20.0,
                                "height": 20.0,
                                "rectanglelabels": ["slot_special_shop"],
                            },
                        },
                    ]
                }
            ],
        },
        {
            "data": {"image": "/data/upload/1/abcd1234-frame_02.png"},
            "annotations": [
                {
                    "result": [
                        {
                            "type": "rectanglelabels",
                            "value": {
                                "x": 0.0,
                                "y": 0.0,
                                "width": 10.0,
                                "height": 10.0,
                                "rectanglelabels": ["slot_partner"],
                            },
                        }
                    ]
                }
            ],
        },
    ]
    in_json = tmp_path / "ls_export.json"
    in_json.write_text(json.dumps(ls_tasks), encoding="utf-8")

    out_dir = tmp_path / "yolo15_out"
    summary = export_dataset(in_json, out_dir, images_dir=img_dir, val_ratio=0.5, seed=7)

    assert summary["exported_images"] == 2
    assert summary["total_boxes"] == 3
    assert summary["train_count"] == 1
    assert summary["val_count"] == 1
    assert (out_dir / "data.yaml").is_file()
    lbl1 = (out_dir / "labels" / "frame_01.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lbl1) == 2
    assert lbl1[0].startswith("10 0.250000 0.400000 0.300000 0.400000")
    assert lbl1[1].startswith("14 0.600000 0.200000 0.200000 0.200000")


def test_crop_and_dedup_slots_visual_dedup_and_aliases(tmp_path: Path):
    import cv2
    from tools.crop_and_dedup_slots import (
        crop_and_dedup_slots,
        normalize_requested_classes,
    )

    # 1. 默认 5 类 & 别名解析 (partner -> slot_partner)
    default_cls = normalize_requested_classes(None)
    assert set(default_cls.values()) == {
        "slot_partner",
        "slot_shop",
        "slot_bench",
        "slot_front",
        "slot_item",
    }
    alias_cls = normalize_requested_classes(["partner", "slot_item"])
    assert alias_cls == {12: "slot_partner", 8: "slot_item"}

    # 2. 构造两张测试图：包含几乎相同但框偏移 2px 的 partner + 两个不同颜色图案的 slot_shop
    in_dir = tmp_path / "imgs"
    in_dir.mkdir()
    out_dir = tmp_path / "out"

    # 生成基础卡片图案
    rng = np.random.default_rng(42)
    card_a = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.circle(card_a, (60, 60), 40, (220, 120, 40), -1)
    cv2.rectangle(card_a, (20, 20), (100, 45), (255, 230, 180), -1)

    card_b = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.rectangle(card_b, (15, 15), (105, 105), (40, 210, 80), -1)
    cv2.circle(card_b, (60, 60), 25, (20, 40, 230), -1)

    frame1 = np.full((400, 600, 3), 30, dtype=np.uint8)
    frame1[40:160, 40:160] = card_a       # slot_partner
    frame1[40:160, 220:340] = card_a      # slot_shop #1
    frame1[40:160, 400:520] = card_b      # slot_shop #2

    # frame2：partner 与 frame1 相同图案但位置微偏 2px 且轻微亮度扰动；slot_shop #1 也重复
    frame2 = np.full((400, 600, 3), 30, dtype=np.uint8)
    noisy_a = np.clip(card_a.astype(np.int16) + rng.integers(-2, 3, card_a.shape), 0, 255).astype(np.uint8)
    frame2[42:162, 42:162] = noisy_a      # slot_partner (重复，但给更高置信度)
    frame2[40:160, 220:340] = noisy_a     # slot_shop (重复)

    p1 = in_dir / "f1.png"
    p2 = in_dir / "f2.png"
    cv2.imencode(".png", frame1)[1].tofile(str(p1))
    cv2.imencode(".png", frame2)[1].tofile(str(p2))

    # 写入同名 YOLO 标签文件（无需启动真实 GPU 权重即可端到端验证）
    # box format: cls xc yc w h conf
    (in_dir / "f1.txt").write_text(
        "\n".join([
            f"12 {100/600:.6f} {100/400:.6f} {120/600:.6f} {120/400:.6f} 0.70",
            f"7 {280/600:.6f} {100/400:.6f} {120/600:.6f} {120/400:.6f} 0.85",
            f"7 {460/600:.6f} {100/400:.6f} {120/600:.6f} {120/400:.6f} 0.88",
        ]) + "\n",
        encoding="utf-8",
    )
    (in_dir / "f2.txt").write_text(
        "\n".join([
            f"12 {102/600:.6f} {102/400:.6f} {120/600:.6f} {120/400:.6f} 0.96",
            f"7 {280/600:.6f} {100/400:.6f} {120/600:.6f} {120/400:.6f} 0.80",
        ]) + "\n",
        encoding="utf-8",
    )

    stats = crop_and_dedup_slots(
        input_path=in_dir,
        output_dir=out_dir,
        classes=["partner", "slot_shop", "slot_bench", "slot_front", "slot_item"],
        dedup_mode="perceptual",
    )

    # partner 检出 2 张，去重保留 1 张，且触发 1 次高置信度择优替换
    assert stats["slot_partner"]["detected"] == 2
    assert stats["slot_partner"]["saved"] == 1
    assert stats["slot_partner"]["replaced"] == 1
    assert len(list((out_dir / "slot_partner").glob("*.png"))) == 1

    # slot_shop 检出 3 张 (card_a x2 + card_b x1)，去重保留 2 张（不误杀不同卡片）
    assert stats["slot_shop"]["detected"] == 3
    assert stats["slot_shop"]["saved"] == 2
    assert stats["slot_shop"]["skipped_dup"] == 1
    assert len(list((out_dir / "slot_shop").glob("*.png"))) == 2

    assert (out_dir / "dedup_summary.json").is_file()


def test_auto_capture_and_crop_with_dedup_and_preload(tmp_path: Path):
    import cv2
    from tools.auto_capture_and_crop import run_auto_capture

    card_a = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(card_a, (50, 50), 32, (210, 110, 30), -1)
    cv2.rectangle(card_a, (15, 15), (85, 35), (250, 220, 160), -1)

    frame = np.full((300, 400, 3), 25, dtype=np.uint8)
    frame[30:130, 30:130] = card_a   # slot_partner (12)
    frame[30:130, 200:300] = card_a  # slot_item (8)

    class _FakeCapturer:
        def capture_single_frame(self, timeout=2.0):
            return frame.copy()

    class _FakeBox:
        def __init__(self, cls_id, conf, xyxy):
            self.cls = [cls_id]
            self.conf = [conf]
            self.xyxy = [xyxy]

    class _FakeYOLO:
        def __call__(self, img, **kwargs):
            return [
                SimpleNamespace(
                    boxes=[
                        _FakeBox(12, 0.91, [30, 30, 130, 130]),
                        _FakeBox(8, 0.88, [200, 30, 300, 130]),
                    ]
                )
            ]

    snaps_dir = tmp_path / "snaps"
    crops_dir = tmp_path / "crops"

    # 第一次运行：抓拍 2 帧，每类检出 2 次但只保存 1 张（第 2 帧被去重）
    s1 = run_auto_capture(
        interval_s=0.01,
        snapshots_dir=snaps_dir,
        crops_dir=crops_dir,
        classes=["partner", "slot_shop", "slot_bench", "slot_front", "slot_item"],
        max_shots=2,
        capturer=_FakeCapturer(),
        yolo_model=_FakeYOLO(),
        skip_elevation=True,
    )
    assert s1["shots"] == 2
    assert s1["stats"]["slot_partner"]["saved"] == 1
    assert s1["stats"]["slot_partner"]["skipped_dup"] == 1
    assert s1["stats"]["slot_item"]["saved"] == 1
    assert s1["stats"]["slot_item"]["skipped_dup"] == 1

    # 第二次重启运行：自动预热历史切片，相同画面 0 新增保存
    s2 = run_auto_capture(
        interval_s=0.01,
        snapshots_dir=snaps_dir,
        crops_dir=crops_dir,
        classes=["partner", "slot_shop", "slot_bench", "slot_front", "slot_item"],
        max_shots=1,
        preload_existing=True,
        capturer=_FakeCapturer(),
        yolo_model=_FakeYOLO(),
        skip_elevation=True,
    )
    assert s2["preloaded"] == 2
    assert s2["stats"]["slot_partner"]["saved"] == 0
    assert s2["stats"]["slot_partner"]["skipped_dup"] == 1
    assert s2["stats"]["slot_item"]["saved"] == 0
    assert s2["stats"]["slot_item"]["skipped_dup"] == 1


