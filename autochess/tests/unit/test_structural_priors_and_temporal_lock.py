# -*- coding: utf-8 -*-
"""L1 卡牌结构先验 + L3 跨帧时序迟滞锁 + L4 补给/奇美拉感知盲区回归测试。

覆盖：
1. 真实图库模板（characters_low）站位图标 / 费用色带的识别准确率与「零误判」约束；
2. 实机截图 shot_0020_135952.png 的真实槽位裁切（含空槽绝不臆断）；
3. zgnqg / kldl / bl / zgn 同色系互斥消歧（站位先验惩罚）；
4. 跨帧迟滞锁防抖 + 连续两帧确认切换 + 空槽 / 换局 / 超时清理；
5. 补给装备低相似度不再被判成 empty(0.0分)（长宽比归一化 + 视觉空槽复核）；
6. 奇美拉弹窗仅使用卡片内部文本（不把左侧羁绊栏拼进选项名）。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytest

from core.decision.rules.supply_rules import SupplyRules
from core.perception._recognizer.card_structural_priors import (
    POSITION_BACK,
    POSITION_BOTH,
    POSITION_FRONT,
    analyze_cost_tier_bar,
    analyze_position_badge,
    cost_penalty,
    detect_cost_tier_bar,
    detect_position_badge,
    is_blank_slot_crop,
    is_visually_empty_item_crop,
    item_aspect_variants,
    load_character_structure_map,
    mask_dynamic_overlays,
    position_penalty,
    rerank_candidates_with_priors,
    resolve_structure,
)
from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
from core.perception._recognizer.slot_temporal_tracker import (
    SlotTemporalTracker,
    normalize_bucket_key,
)
from core.state_machine.nodes.modals.base import (
    clean_option_text,
    extract_card_internal_text,
    resolve_card_option_text,
)
from core.state_machine.nodes.modals.chimera_garden import match_chimera_garden_cards

_WORKING_DIR = Path(__file__).resolve().parents[2]
_ROOT_DIR = _WORKING_DIR.parent
_GALLERY_LOW = _ROOT_DIR / "YOLO" / "deep_metric" / "gallery" / "characters_low"
_GALLERY_ITEMS = _ROOT_DIR / "YOLO" / "deep_metric" / "gallery" / "items"
_SHOT = _WORKING_DIR / "captures" / "interval_20261128_135852" / "shot_0020_135952.png"
_ALIAS = _WORKING_DIR / "data" / "character_alias.json"
_CHARACTERS = _WORKING_DIR / "data" / "characters.json"

# 实机截图 shot_0020_135952.png 的 YOLO 真实槽位框（2K 分辨率 2562x1479）
_REAL_SLOTS: Dict[str, List[int]] = {
    "front1": [910, 484, 1079, 654],
    "front2": [1101, 487, 1265, 656],
    "front3": [1481, 485, 1649, 655],
    "mid1": [723, 830, 886, 1000],
    "mid2": [907, 830, 1080, 1004],
    "mid3": [1098, 829, 1269, 1007],
    "bench1": [513, 1164, 656, 1338],
    "bench2": [681, 1170, 821, 1337],
    "bench3": [847, 1169, 989, 1338],
    "bench4": [1015, 1166, 1155, 1337],
    "bench5": [1180, 1166, 1321, 1339],
    "bench6": [1341, 1164, 1494, 1343],
}


def _load_gallery_samples() -> List[Any]:
    if not (_GALLERY_LOW.is_dir() and _ALIAS.is_file() and _CHARACTERS.is_file()):
        return []
    aliases = json.loads(_ALIAS.read_text(encoding="utf-8"))
    chars = {c["name"]: c for c in json.loads(_CHARACTERS.read_text(encoding="utf-8")) if isinstance(c, dict)}
    out = []
    for path in sorted(_GALLERY_LOW.glob("*.png")):
        label = path.stem
        meta = chars.get(aliases.get(label, ""))
        if not meta or not meta.get("position") or not meta.get("cost"):
            continue
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue
        out.append((label, img, int(meta["cost"]), str(meta["position"])))
    return out


def _crop_real(frame: np.ndarray, key: str) -> np.ndarray:
    x1, y1, x2, y2 = _REAL_SLOTS[key]
    return frame[y1:y2, x1:x2]


class _StubMetricEngine:
    """按脚本返回候选的假特征引擎（记录每次 query_batch 调用）。"""

    def __init__(self, scripted: List[List[Dict[str, Any]]]):
        self.scripted = list(scripted)
        self.calls: List[Dict[str, Any]] = []
        self.gallery = SimpleNamespace(categories=("characters", "characters_low", "items"))

    def query_batch(self, crops, categories=None, top_k=3, min_similarity=0.35, multiscale=False, **kwargs):
        self.calls.append({"n": len(crops), "multiscale": bool(multiscale)})
        if not self.scripted:
            return [[] for _ in crops]
        return [list(self.scripted.pop(0)) for _ in crops]


def _candidate(name: str, sim: float, margin: float = 0.05) -> Dict[str, Any]:
    return {
        "name": name,
        "canonical_name": name,
        "similarity": float(sim),
        "margin": float(margin),
        "category": "characters_low",
        "template_path": f"{name}.png",
    }


# ===========================================================================
# 1. 真实模板库：站位图标 / 费用色带
# ===========================================================================
class TestStructuralPriorsOnRealGallery:
    @classmethod
    def setup_class(cls) -> None:
        cls.samples = _load_gallery_samples()
        if not cls.samples:
            pytest.skip("真实图库模板不存在，跳过结构先验实测")

    def test_position_badge_accuracy_and_zero_false_positive(self) -> None:
        correct = 0
        missed = 0
        wrong: List[str] = []
        for label, img, _cost, position in self.samples:
            detected, conf = detect_position_badge(img)
            if detected is None:
                missed += 1
                continue
            if detected == position and conf >= 0.5:
                correct += 1
            else:
                wrong.append(f"{label}: exp={position} got={detected} conf={conf:.2f}")
        total = len(self.samples)
        assert not wrong, f"站位图标出现误判（绝不允许）：{wrong}"
        assert correct / total >= 0.80, f"站位图标准确率过低: {correct}/{total} = {correct / total:.3f}"
        assert correct >= 50, f"有效检出过少: {correct}/{total}（漏检 {missed}）"

    def test_cost_tier_bar_accuracy(self) -> None:
        correct = 0
        missed = 0
        wrong: List[str] = []
        for label, img, cost, _position in self.samples:
            detected, conf = detect_cost_tier_bar(img)
            if detected is None:
                missed += 1
                continue
            if detected == cost and conf >= 0.5:
                correct += 1
            else:
                wrong.append(f"{label}: exp={cost} got={detected} conf={conf:.2f}")
        total = len(self.samples)
        assert correct / total >= 0.85, f"费用色带准确率过低: {correct}/{total} = {correct / total:.3f}"
        assert len(wrong) <= 3, f"费用色带误判过多: {wrong}（漏检 {missed}）"

    def test_template_without_badge_never_forces_position(self) -> None:
        """zgn.png 模板天然缺失站位图标 -> 必须 (None, 低置信度)，绝不强行过滤。"""
        path = _GALLERY_LOW / "zgn.png"
        if not path.is_file():
            pytest.skip("zgn.png 模板不存在")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        position, conf = detect_position_badge(img)
        assert position is None
        assert conf <= 0.30
        info = analyze_position_badge(img)
        assert info["reason"] in ("badge_not_found", "blank_slot")

    def test_blank_slot_never_yields_structure(self) -> None:
        blank = np.full((170, 170, 3), 32, dtype=np.uint8)
        assert is_blank_slot_crop(blank) is True
        assert detect_position_badge(blank) == (None, 0.0)
        assert detect_cost_tier_bar(blank) == (None, 0.0)
        assert analyze_cost_tier_bar(blank)["reason"] == "blank_slot"

    def test_mask_dynamic_overlays_is_identity_by_default(self) -> None:
        if not (_GALLERY_LOW / "zgnqg.png").is_file():
            pytest.skip("zgnqg.png 模板不存在")
        img = cv2.imread(str(_GALLERY_LOW / "zgnqg.png"), cv2.IMREAD_COLOR)
        # 实测未重训 DINOv2 模板对齐会被掩码破坏 -> 默认必须恒等，只有实测不降反升才允许开启
        assert np.array_equal(mask_dynamic_overlays(img, "characters_low"), img)
        assert np.array_equal(mask_dynamic_overlays(img, "items"), img)
        rec = mask_dynamic_overlays(img, "characters_low", mask_recommend=True)
        h, w = img.shape[:2]
        assert not np.array_equal(
            rec[int(h * 0.06) : int(h * 0.30), int(w * 0.06) : int(w * 0.30)],
            img[int(h * 0.06) : int(h * 0.30), int(w * 0.06) : int(w * 0.30)],
        )
        # 右上角站位图标不参与屏蔽 -> 站位结论不变
        assert detect_position_badge(rec)[0] == detect_position_badge(img)[0]


# ===========================================================================
# 2. 实机截图真实槽位
# ===========================================================================
class TestShot0020RealSlots:
    @classmethod
    def setup_class(cls) -> None:
        if not _SHOT.is_file():
            pytest.skip("实机截图 shot_0020_135952.png 不存在")
        cls.frame = cv2.imread(str(_SHOT), cv2.IMREAD_COLOR)
        if cls.frame is None:
            pytest.skip("实机截图无法读取")

    @pytest.mark.parametrize(
        "slot_key,expect_position,expect_cost",
        [
            ("front1", POSITION_FRONT, 3),
            ("front3", POSITION_BACK, 1),
            ("mid1", POSITION_BACK, 1),
            ("bench1", POSITION_BOTH, 1),
            ("bench2", POSITION_BOTH, 1),
            ("bench4", POSITION_BACK, 1),
            ("bench5", POSITION_BOTH, 1),
        ],
    )
    def test_occupied_slot_structure(self, slot_key: str, expect_position: str, expect_cost: int) -> None:
        crop = _crop_real(self.frame, slot_key)
        position, conf = detect_position_badge(crop)
        assert position == expect_position, f"{slot_key} 站位识别错误: {position} != {expect_position}"
        assert conf >= 0.6
        cost, cost_conf = detect_cost_tier_bar(crop)
        assert cost == expect_cost, f"{slot_key} 费用识别错误: {cost} != {expect_cost}"
        assert cost_conf >= 0.55

    @pytest.mark.parametrize("slot_key", ["mid2", "mid3", "bench6"])
    def test_empty_slot_returns_none(self, slot_key: str) -> None:
        crop = _crop_real(self.frame, slot_key)
        assert is_blank_slot_crop(crop) is True
        assert detect_position_badge(crop) == (None, 0.0)
        assert detect_cost_tier_bar(crop) == (None, 0.0)

    def test_occluded_vfx_badge_degrades_gracefully(self) -> None:
        """front2 被青蓝色技能特效横穿，允许低置信但仍须给出合法值或 None。"""
        crop = _crop_real(self.frame, "front2")
        position, conf = detect_position_badge(crop)
        assert position in (None, POSITION_FRONT, POSITION_BACK, POSITION_BOTH)
        assert 0.0 <= conf <= 1.0

    def test_detected_pairs_exist_in_character_table(self) -> None:
        table = load_character_structure_map()
        pairs = {
            (int(v["cost"]), str(v["position"]))
            for v in table.values()
            if v.get("cost") and v.get("position")
        }
        assert (1, POSITION_BACK) in pairs
        assert (3, POSITION_FRONT) in pairs
        for key in ("front1", "front3", "bench1"):
            crop = _crop_real(self.frame, key)
            position, _pc = detect_position_badge(crop)
            cost, _cc = detect_cost_tier_bar(crop)
            assert (cost, position) in pairs, f"{key} 检出 ({cost},{position}) 不在 61 角色结构表中"


# ===========================================================================
# 3. zgnqg / kldl / bl / zgn 同色系互斥消歧
# ===========================================================================
class TestSameColorConfusableDisambiguation:
    def test_structure_table_covers_confusable_set(self) -> None:
        expect = {
            "zgnqg": (2, POSITION_BOTH),
            "kldl": (1, POSITION_BACK),
            "bl": (2, POSITION_BACK),
            "zgn": (2, POSITION_FRONT),
            "jy": (1, POSITION_BOTH),
            "shen": (1, POSITION_BOTH),
            "jq": (3, POSITION_FRONT),
        }
        for label, (cost, position) in expect.items():
            assert resolve_structure(label) == (cost, position), f"{label} 结构映射错误"

    def test_back_badge_downweights_front_and_both_candidates(self) -> None:
        assert position_penalty(POSITION_BACK, 0.95, POSITION_FRONT) <= 0.35
        assert position_penalty(POSITION_BACK, 0.95, POSITION_BOTH) <= 0.60
        assert position_penalty(POSITION_BACK, 0.95, POSITION_BACK) == 1.0
        # 低置信检出不得惩罚（绝不强行误滤）
        assert position_penalty(POSITION_BACK, 0.45, POSITION_BOTH) == 1.0

    def test_both_badge_downweights_pure_back_candidate(self) -> None:
        assert position_penalty(POSITION_BOTH, 0.95, POSITION_BACK) <= 0.60
        assert position_penalty(POSITION_BOTH, 0.95, POSITION_FRONT) <= 0.60
        assert position_penalty(POSITION_BOTH, 0.95, POSITION_BOTH) == 1.0

    def test_cost_penalty_is_mild(self) -> None:
        assert cost_penalty(2, 0.95, 2) == 1.0
        assert 0.80 <= cost_penalty(2, 0.95, 3) < 1.0
        assert 0.70 <= cost_penalty(2, 0.95, 5) < cost_penalty(2, 0.95, 3)
        assert cost_penalty(None, 0.95, 3) == 1.0

    def test_rerank_flips_zgnqg_vs_kldl(self) -> None:
        # 特征层把 zgnqg 排在前面（同色系误认），但站位图标高置信显示「后排」
        cands = [
            _candidate("zgnqg", 0.86, 0.06),
            _candidate("kldl", 0.83, 0.04),
            _candidate("bl", 0.82, 0.03),
        ]
        ranked = rerank_candidates_with_priors(cands, detected_position=POSITION_BACK, position_conf=0.95)
        assert ranked[0]["name"] != "zgnqg", "高置信后排图标未能压制 zgnqg(前后排) 候选"
        assert ranked[0]["name"] in ("kldl", "bl")
        zgnqg = next(c for c in ranked if c["name"] == "zgnqg")
        assert zgnqg["position_penalty"] <= 0.60

        # 反向：检出「前后排」时必须压制纯后排候选
        cands2 = [
            _candidate("kldl", 0.86, 0.06),
            _candidate("bl", 0.85, 0.05),
            _candidate("zgnqg", 0.84, 0.04),
        ]
        ranked2 = rerank_candidates_with_priors(cands2, detected_position=POSITION_BOTH, position_conf=0.95)
        assert ranked2[0]["name"] == "zgnqg"

    def test_rerank_front_icon_rejects_back_candidate(self) -> None:
        cands = [
            _candidate("bl", 0.87, 0.05),
            _candidate("zgn", 0.84, 0.04),
        ]
        ranked = rerank_candidates_with_priors(cands, detected_position=POSITION_FRONT, position_conf=0.92)
        assert ranked[0]["name"] == "zgn", "前排图标未能压制 白露(后排) 候选"

    def test_no_prior_keeps_original_order(self) -> None:
        cands = [_candidate("a", 0.70), _candidate("b", 0.80)]
        assert [c["name"] for c in rerank_candidates_with_priors(cands)] == ["a", "b"]


# ===========================================================================
# 4. 跨帧时序迟滞锁
# ===========================================================================
class TestSlotTemporalHysteresis:
    def test_bucket_key_is_resolution_invariant(self) -> None:
        k1080 = normalize_bucket_key("slot_front", 1920 * 0.31, 1080 * 0.52, 1920, 1080)
        k2k = normalize_bucket_key("slot_front", 2560 * 0.31, 1440 * 0.52, 2560, 1440)
        k4k = normalize_bucket_key("slot_front", 3840 * 0.31, 2160 * 0.52, 3840, 2160)
        assert k1080 == k2k == k4k

    def test_single_frame_flicker_is_suppressed(self) -> None:
        tracker = SlotTemporalTracker()
        key = normalize_bucket_key("slot_front", 500, 500, 1920, 1080)
        first = tracker.observe(key, "知更鸟·晴歌", similarity=0.84, margin=0.05, ts=1000.0)
        assert first["name"] == "知更鸟·晴歌"
        assert first["locked"] is False
        for name in ("刻律德菈", "白露", "刻律德菈"):
            decision = tracker.observe(key, name, similarity=0.85, margin=0.06, ts=1000.5)
            assert decision["name"] == "知更鸟·晴歌", "单帧闪烁必须保持锁定身份"
            assert decision["temporal_stabilized"] is True
            assert decision["switched"] is False

    def test_high_confidence_high_margin_switches_immediately(self) -> None:
        tracker = SlotTemporalTracker()
        key = ("slot_front", 3, 4)
        tracker.observe(key, "刻律德菈", similarity=0.83, margin=0.04, ts=1.0)
        decision = tracker.observe(key, "知更鸟·晴歌", similarity=0.90, margin=0.20, ts=2.0)
        assert decision["switched"] is True
        assert decision["name"] == "知更鸟·晴歌"
        assert decision["reason"] == "switch_strong"

    def test_two_consecutive_frames_confirm_switch(self) -> None:
        tracker = SlotTemporalTracker()
        key = ("slot_bench", 7, 20)
        tracker.observe(key, "景元", similarity=0.80, margin=0.04, ts=1.0)
        d1 = tracker.observe(key, "灵砂", similarity=0.82, margin=0.05, ts=2.0)
        assert d1["name"] == "景元"
        assert d1["temporal_stabilized"] is True
        d2 = tracker.observe(key, "灵砂", similarity=0.82, margin=0.05, ts=3.0)
        assert d2["switched"] is True
        assert d2["reason"] == "switch_confirmed"
        assert d2["name"] == "灵砂"

    def test_pending_switch_resets_on_disagreement(self) -> None:
        tracker = SlotTemporalTracker()
        key = ("slot_front", 2, 2)
        tracker.observe(key, "椒丘", ts=1.0)
        tracker.observe(key, "景元", similarity=0.80, margin=0.03, ts=2.0)
        tracker.observe(key, "灵砂", similarity=0.80, margin=0.03, ts=3.0)
        d = tracker.observe(key, "景元", similarity=0.80, margin=0.03, ts=4.0)
        assert d["name"] == "椒丘", "不连续的候选不得累计确认帧"

    def test_empty_slot_clears_lock(self) -> None:
        tracker = SlotTemporalTracker()
        key = ("slot_bench", 9, 20)
        tracker.observe(key, "白露", similarity=0.86, margin=0.06, ts=1.0)
        hold = tracker.observe(key, "", empty=True, ts=2.0)
        assert hold["name"] == "白露"
        cleared = tracker.observe(key, "", empty=True, ts=3.0)
        assert cleared["name"] == ""
        assert cleared["reason"] == "empty_clear"
        assert len(tracker) == 0

    def test_reset_clears_everything(self) -> None:
        tracker = SlotTemporalTracker()
        tracker.observe(("slot_front", 1, 1), "甲", ts=1.0)
        tracker.observe(("slot_front", 2, 1), "乙", ts=1.0)
        assert len(tracker) == 2
        tracker.reset("match_switch")
        assert len(tracker) == 0
        assert tracker.snapshot() == []

    def test_resolution_change_resets_buckets(self) -> None:
        tracker = SlotTemporalTracker()
        tracker.begin_frame(1920, 1080)
        tracker.observe(("slot_front", 5, 9), "甲", ts=1.0)
        assert len(tracker) == 1
        tracker.begin_frame(3840, 2160)
        assert len(tracker) == 0, "分辨率突变必须清空旧桶，避免跨分辨率错位"

    def test_idle_timeout_clears_stale_slots(self) -> None:
        tracker = SlotTemporalTracker(stale_seconds=5.0)
        key = ("slot_front", 4, 4)
        tracker.observe(key, "甲", ts=0.0)
        assert len(tracker) == 1
        tracker.end_frame([], ts=1.0)
        tracker.end_frame([], ts=10.0)
        assert len(tracker) == 0, "离开备战界面超时必须清理过期槽位"

    def test_missing_slot_cleared_after_absent_frames(self) -> None:
        tracker = SlotTemporalTracker()
        key = ("slot_bench", 11, 21)
        tracker.observe(key, "甲", ts=1.0)
        for step in range(4):
            tracker.end_frame([("slot_bench", 11, 21)] if step == 0 else [], ts=2.0 + step)
        tracker.end_frame([("slot_front", 1, 1)], ts=9.0)
        tracker.end_frame([("slot_front", 1, 1)], ts=10.0)
        tracker.end_frame([("slot_front", 1, 1)], ts=11.0)
        tracker.end_frame([("slot_front", 1, 1)], ts=12.0)
        assert tracker.locked_name(key) is None


# ===========================================================================
# 5. SlotMetricMatcher 集成：迟滞锁 + 补给装备不再判空
# ===========================================================================
class TestMatcherIntegration:
    @staticmethod
    def _owner(engine: _StubMetricEngine) -> Any:
        lock = threading.RLock()
        return SimpleNamespace(
            metric_engine=engine,
            ocr_engine=None,
            _get_cache_lock=lambda: lock,
            _temporal_owner=True,
        )

    @staticmethod
    def _season() -> Any:
        return SimpleNamespace(
            characters={"知更鸟·晴歌": {}, "刻律德菈": {}, "白露": {}, "景元": {}, "灵砂": {}},
            resolve_character_name=lambda s: s,
            resolve_equipment_name=lambda s: s,
        )

    def test_temporal_lock_holds_identity_across_frames(self) -> None:
        frame = np.full((540, 960, 3), 90, dtype=np.uint8)
        cv2.rectangle(frame, (200, 120), (330, 260), (180, 180, 180), -1)
        dets = [{"class_name": "slot_front", "box": [200, 120, 330, 260], "center": (265, 190)}]
        engine = _StubMetricEngine(
            [
                # 第 1 帧：特征层认为 知更鸟·晴歌（高 margin，不触发二段多尺度）
                [_candidate("知更鸟·晴歌", 0.85, 0.20), _candidate("刻律德菈", 0.80, 0.05)],
                # 第 2 帧：特征层翻到 刻律德菈（低 margin，会触发一次二段精查）
                [_candidate("刻律德菈", 0.84, 0.05), _candidate("白露", 0.83, 0.04)],
                [_candidate("刻律德菈", 0.84, 0.05), _candidate("白露", 0.83, 0.04)],
            ]
        )
        owner = self._owner(engine)
        SlotMetricMatcher.run_metric_stage(owner, frame, dets, True, self._season())
        assert dets[0]["name"] == "知更鸟·晴歌"
        # 第二帧特征层翻到 刻律德菈，但迟滞锁必须保持 知更鸟·晴歌
        # 帧内容必须显著变化（绕开 ±3px 抖动缓存，确保真的重跑特征检索）
        frame2 = frame.copy()
        rng = np.random.default_rng(7)
        frame2[120:260, 200:330] = rng.integers(0, 255, (140, 130, 3), dtype=np.uint8)
        dets2 = [{"class_name": "slot_front", "box": [200, 120, 330, 260], "center": (265, 190)}]
        SlotMetricMatcher.run_metric_stage(owner, frame2, dets2, True, self._season())
        assert dets2[0]["name"] == "知更鸟·晴歌", "单帧 Top1 翻转必须被迟滞锁压住"
        assert dets2[0].get("temporal_stabilized") is True

    def test_temporal_reset_helper_clears_locks(self) -> None:
        frame = np.full((540, 960, 3), 90, dtype=np.uint8)
        dets = [{"class_name": "slot_bench", "box": [100, 300, 220, 430], "center": (160, 365)}]
        engine = _StubMetricEngine([[_candidate("景元", 0.88, 0.09)]])
        owner = self._owner(engine)
        SlotMetricMatcher.run_metric_stage(owner, frame, dets, True, self._season())
        tracker = getattr(owner, "_slot_temporal_tracker", None)
        assert isinstance(tracker, SlotTemporalTracker)
        assert len(tracker) >= 1
        SlotMetricMatcher.reset_temporal_tracker(owner)
        assert len(owner._slot_temporal_tracker) == 0

    def test_low_similarity_item_is_not_empty(self) -> None:
        """补给/装备槽位相似度 0.38 的真装备绝不能被判成 empty(0.0分)。"""
        frame = np.full((540, 960, 3), 30, dtype=np.uint8)
        # 造一个「竖长补给卡 + 真实装备图标」的裁切，保证视觉上不是空槽
        icon = np.zeros((147, 147, 3), dtype=np.uint8)
        cv2.circle(icon, (74, 74), 52, (40, 120, 210), -1)
        cv2.circle(icon, (74, 74), 30, (235, 240, 245), -1)
        tall = np.full((320, 160, 3), 24, dtype=np.uint8)
        tall[30:177, 6:153] = icon
        frame[100:420, 400:560] = tall
        dets = [{"class_name": "slot_item", "box": [400, 100, 560, 420], "center": (480, 260)}]
        engine = _StubMetricEngine([[_candidate("奇兽花园星徽", 0.38, 0.04)]])
        owner = self._owner(engine)
        SlotMetricMatcher.run_metric_stage(owner, frame, dets, True, self._season())
        assert dets[0].get("is_empty") is not True
        assert dets[0]["name"] != "empty"
        assert dets[0].get("low_confidence") is True

    def test_blank_item_slot_still_empty(self) -> None:
        frame = np.full((540, 960, 3), 28, dtype=np.uint8)
        dets = [{"class_name": "slot_item", "box": [400, 100, 560, 420], "center": (480, 260)}]
        engine = _StubMetricEngine([[_candidate("奇兽花园星徽", 0.60, 0.05)]])
        owner = self._owner(engine)
        SlotMetricMatcher.run_metric_stage(owner, frame, dets, True, self._season())
        assert dets[0].get("is_empty") is True
        assert dets[0]["name"] == "empty"


# ===========================================================================
# 6. 补给 / 奇美拉 感知盲区回归
# ===========================================================================
class TestSupplyAndChimeraRegression:
    def test_item_aspect_variants_align_to_square(self) -> None:
        tall = np.random.randint(0, 255, (320, 160, 3), dtype=np.uint8)
        variants = item_aspect_variants(tall)
        assert 1 <= len(variants) <= 3
        for var in variants:
            assert var.shape[0] == var.shape[1] == 160
        square = np.random.randint(0, 255, (150, 150, 3), dtype=np.uint8)
        assert item_aspect_variants(square) == []

    def test_visual_empty_detection(self) -> None:
        blank = np.full((150, 150, 3), 40, dtype=np.uint8)
        assert is_visually_empty_item_crop(blank) is True
        textured = np.random.randint(0, 255, (150, 150, 3), dtype=np.uint8)
        assert is_visually_empty_item_crop(textured) is False

    def test_supply_item_score_never_reports_empty(self) -> None:
        engine = SimpleNamespace(
            main_bond=None,
            special_overrides=None,
            get_active_support_bonds=lambda: [],
        )
        eq_mgr = SimpleNamespace(
            resolve_equipment_name=lambda s: s,
            calculate_item_score=lambda s: 10.0,
        )
        score, name, high = SupplyRules.score_supply_item(
            engine,
            {"match": {"friendly_name": "empty", "canonical_name": "empty"}, "name": "empty"},
            eq_mgr,
            [],
        )
        assert (score, name, high) == (0.0, "", False)

    def test_supply_label_has_no_empty_equipment(self) -> None:
        frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        blank_item = {"class_name": "slot_item", "is_empty": True, "name": "empty",
                      "box": [200, 800, 360, 1000], "center": (280, 900)}
        ctx = SimpleNamespace(
            detections=[blank_item],
            frame=frame,
            ocr_tokens=[],
            all_ocr_text="",
            extra_info={},
            get_unique_cards=lambda cls=None: [],
        )
        engine = SimpleNamespace(
            main_bond=None,
            special_overrides=None,
            get_active_support_bonds=lambda: [],
            derive_main_bond=lambda *a, **k: None,
            _extract_unit_raw_name=lambda u: "",
            resolve_role_name=lambda s: s,
            _score_role_effective=lambda *a, **k: 0.0,
            get_character_cost=lambda n: 0,
            _get_effective_role_bonds=lambda *a, **k: [],
        )
        plan = SupplyRules.plan_supply_decision(engine, ctx)
        assert "装备empty" not in str(plan.get("reason", ""))

    def test_supply_node_detects_visible_items(self) -> None:
        from core.state_machine.nodes.supply_node import SupplyStateNode

        frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        icon = np.zeros((147, 147, 3), dtype=np.uint8)
        cv2.circle(icon, (74, 74), 50, (30, 110, 200), -1)
        frame[800:947, 200:347] = icon
        visible = SimpleNamespace(
            detections=[{"class_name": "slot_item", "is_empty": True, "box": [200, 800, 347, 947]}],
            frame=frame,
        )
        assert SupplyStateNode._has_visible_item_slots(visible) is True
        blank = SimpleNamespace(
            detections=[{"class_name": "slot_item", "is_empty": True, "box": [200, 800, 347, 947]}],
            frame=np.full((1080, 1920, 3), 30, dtype=np.uint8),
        )
        assert SupplyStateNode._has_visible_item_slots(blank) is False

    def test_chimera_text_excludes_background_bond_panel(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        tokens = [
            {"text": "召唤", "center": (120, 300)},
            {"text": "梦境交织", "center": (140, 360)},
            {"text": "0.0", "center": (200, 420)},
            {"text": "奇兽花园", "center": (150, 480)},
            {"text": "长夜月", "center": (700, 420)},
            {"text": "确认选择", "center": (960, 980)},
        ]
        ctx = SimpleNamespace(frame=frame, ocr_tokens=tokens, detections=[], all_ocr_text="")
        card = {"class_name": "slot_shop", "box": [560, 300, 860, 640], "center": (710, 470)}
        internal = extract_card_internal_text(card, ctx)
        assert internal == "长夜月"
        assert "梦境交织" not in internal
        assert "奇兽花园" not in internal
        assert "0.0" not in internal
        assert resolve_card_option_text(card, ctx) == "长夜月"

    def test_clean_option_text_strips_scores(self) -> None:
        assert clean_option_text("召唤梦境交织0.0奇兽花园长夜月") == "召唤梦境交织奇兽花园长夜月"
        assert clean_option_text(" 1.5倍 暴击 ") == "倍暴击"

    def test_chimera_option_name_uses_only_card_text(self) -> None:
        cfg = {"by_name": {"长夜月": {}}, "trigger_keywords": ["奇兽花园"]}
        ui = {"chimera_garden": {"trigger_keywords": [], "todo_prefix": "TODO_"}}
        card = {"class_name": "slot_shop", "box": [560, 300, 860, 640], "center": (710, 470)}
        matched = match_chimera_garden_cards([(card, "长夜月")], cfg, "奇兽花园确认选择", ui_keywords=ui)
        assert matched and matched[0][1] == "长夜月"
        # 即便上游送进了被污染的文本，选项名也不得包含背景栏长串
        polluted = match_chimera_garden_cards(
            [(card, "召唤梦境交织0.0奇兽花园长夜月")], cfg, "奇兽花园", ui_keywords=ui
        )
        assert polluted and polluted[0][1] == "长夜月"

    def test_chimera_fallback_name_is_clean(self) -> None:
        cfg = {"by_name": {}, "trigger_keywords": ["奇兽花园"]}
        ui = {"chimera_garden": {"trigger_keywords": [], "todo_prefix": "TODO_"}}
        card = {"class_name": "slot_shop", "box": [560, 300, 860, 640], "center": (710, 470)}
        matched = match_chimera_garden_cards([(card, "迷雾奇美拉 0.0")], cfg, "奇兽花园", ui_keywords=ui)
        assert matched
        name = matched[0][1]
        assert "0.0" not in name
        assert name.startswith("迷雾奇美拉")
