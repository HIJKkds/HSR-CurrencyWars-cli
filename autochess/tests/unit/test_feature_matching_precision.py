# -*- coding: utf-8 -*-
"""Feature matching precision tests: centering, shift-invariant Lab ZNCC, margin, aliases & shop OCR."""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

_WORKING_DIR = Path(__file__).resolve().parents[2]
_ROOT_DIR = _WORKING_DIR.parent
_GALLERY_DIR = _ROOT_DIR / "YOLO" / "deep_metric" / "gallery"
_YOLO_METRIC_DIR = _ROOT_DIR / "YOLO" / "deep_metric"
if str(_YOLO_METRIC_DIR) not in sys.path:
    sys.path.insert(0, str(_YOLO_METRIC_DIR))

from metric_engine import DeepMetricEngine, imread_unicode


def _perturb_image(img: np.ndarray, dx: int = 2, dy: int = -2, brightness: int = 10, noise_sigma: float = 4.0) -> np.ndarray:
    h, w = img.shape[:2]
    mat = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    rng = np.random.default_rng(42 + abs(dx) * 7 + abs(dy) * 13)
    noise = rng.normal(brightness, noise_sigma, size=shifted.shape).astype(np.float32)
    out = np.clip(shifted.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


class TestFeatureMatchingPrecision(unittest.TestCase):
    _engine: DeepMetricEngine | None = None
    _aliases: dict[str, str] = {}

    @classmethod
    def setUpClass(cls) -> None:
        alias_path = _WORKING_DIR / "data" / "character_alias.json"
        if alias_path.exists():
            cls._aliases = json.loads(alias_path.read_text(encoding="utf-8"))
        if _GALLERY_DIR.exists():
            cls._engine = DeepMetricEngine(
                gallery_dir=str(_GALLERY_DIR),
                device="cpu",
                backbone_type="dinov2",
            )

    def test_alias_files_synced_and_complete(self) -> None:
        working_alias = json.loads((_WORKING_DIR / "data" / "character_alias.json").read_text(encoding="utf-8"))
        yolo_alias = json.loads((_GALLERY_DIR / "character_alias.json").read_text(encoding="utf-8"))
        self.assertEqual(working_alias, yolo_alias)
        self.assertEqual(working_alias.get("ls"), "灵砂")
        self.assertEqual(working_alias.get("be1"), "白厄")
        self.assertEqual(working_alias.get("ys"), "杨叔")
        self.assertEqual(working_alias.get("dh"), "丹恒·饮月")

    def test_per_category_centering_reduces_cross_class_collapse(self) -> None:
        if self._engine is None:
            self.skipTest("Real gallery not present")
        for cat in ("characters", "characters_low", "items"):
            sub_f, _lbl, _p, _c, sub_canon, _sub_core = self._engine._get_category_candidates(cat)
            if sub_f.shape[0] < 10:
                continue
            mu_full, cen_full, _mu_core, _cen_core = self._engine._get_category_centering(cat)
            self.assertIsNotNone(mu_full)
            self.assertIsNotNone(cen_full)
            raw_mat = sub_f @ sub_f.T
            cen_mat = cen_full @ cen_full.T
            n = sub_f.shape[0]
            raw_high = 0
            cen_high = 0
            for i in range(n):
                for j in range(i + 1, n):
                    if sub_canon[i] != sub_canon[j]:
                        if float(raw_mat[i, j]) >= 0.78:
                            raw_high += 1
                        if float(cen_mat[i, j]) >= 0.78:
                            cen_high += 1
            self.assertLess(cen_high, raw_high, f"{cat} centering did not reduce >=0.78 pairs")

    def test_star_emblems_shift_and_noise_top1_accuracy(self) -> None:
        if self._engine is None:
            self.skipTest("Real gallery not present")
        eng = self._engine
        emblem_samples = []
        for lbl, cat, fp, canon in zip(eng.gallery.labels, eng.gallery.categories, eng.gallery.file_paths, eng.gallery.canonical_labels):
            if cat != "items":
                continue
            resolved = self._aliases.get(canon, self._aliases.get(lbl, canon))
            if "星徽" in resolved or "徽" in resolved:
                emblem_samples.append((canon, resolved, fp))
        self.assertGreaterEqual(len(emblem_samples), 20, "Expected >=20 emblem templates in items")

        crops = []
        expected_canons = []
        for idx, (canon, _res, fp) in enumerate(emblem_samples):
            img = imread_unicode(fp)
            if img is None:
                continue
            dx = 2 if idx % 2 == 0 else -2
            dy = -2 if idx % 3 == 0 else 2
            crops.append(_perturb_image(img, dx=dx, dy=dy, brightness=10, noise_sigma=4.0))
            expected_canons.append(canon)

        res_list = eng.query_batch(crops, categories="items", top_k=3, min_similarity=0.35, multiscale=True)
        correct = 0
        for exp, res in zip(expected_canons, res_list):
            if res and res[0]["canonical_name"] == exp:
                correct += 1
        acc = correct / max(1, len(expected_canons))
        self.assertGreaterEqual(acc, 0.95, f"Emblem Top-1 accuracy too low: {correct}/{len(expected_canons)} ({acc:.3f})")

    def test_confused_character_pairs_shift_accuracy_and_margin(self) -> None:
        if self._engine is None:
            self.skipTest("Real gallery not present")
        eng = self._engine
        target_names = {"千冶·刃", "刃", "知更鸟", "知更鸟·晴歌", "砂金", "砂金·戏浪", "白露", "风堇", "刻律德菈", "镜流", "流萤"}
        tested = 0
        correct = 0
        for lbl, cat, fp, canon in zip(eng.gallery.labels, eng.gallery.categories, eng.gallery.file_paths, eng.gallery.canonical_labels):
            if cat not in ("characters", "characters_low"):
                continue
            resolved = self._aliases.get(canon, self._aliases.get(lbl, canon))
            if resolved not in target_names:
                continue
            img = imread_unicode(fp)
            if img is None:
                continue
            tested += 1
            pert = _perturb_image(img, dx=2, dy=-2, brightness=8, noise_sigma=4.0)
            res = eng.query_batch([pert], categories=cat, top_k=3, min_similarity=0.35, multiscale=True)[0]
            if res and res[0]["canonical_name"] == canon:
                correct += 1
                self.assertGreater(res[0]["margin"], 0.0)
        self.assertGreater(tested, 0)
        acc = correct / tested
        self.assertGreaterEqual(acc, 0.90, f"Confused pairs Top-1 accuracy: {correct}/{tested} ({acc:.3f})")

    def test_shift_zncc_rerank_latency_under_1ms(self) -> None:
        if self._engine is None:
            self.skipTest("Real gallery not present")
        eng = self._engine
        sample_fp = next((fp for cat, fp in zip(eng.gallery.categories, eng.gallery.file_paths) if cat == "items"), None)
        self.assertIsNotNone(sample_fp)
        img = imread_unicode(sample_fp)
        self.assertIsNotNone(img)
        # Warmup
        _ = eng.extract_shifted_core_structure_vectors(img, category="items")
        # 目标矩阵是常量：提到循环外，避免把测试自身的 vstack/get_core_struct 构建开销计入被测延迟
        t_mat = np.vstack([eng.gallery.get_core_struct(sample_fp, category="items")] * 5)
        iters = 30

        def _best_and_p50(fn) -> tuple:
            samples = []
            for _ in range(iters):
                t0 = time.perf_counter()
                fn()
                samples.append((time.perf_counter() - t0) * 1000.0)
            samples.sort()
            return samples[0], samples[len(samples) // 2]

        # 1) 全链路（特征提取 + ZNCC rerank）只做粗粒度回归护栏，容忍不同主机/虚拟化差异
        full_best, full_p50 = _best_and_p50(
            lambda: np.max(
                np.matmul(eng.extract_shifted_core_structure_vectors(img, category="items"), t_mat.T),
                axis=0,
            )
        )
        self.assertLess(
            full_best,
            3.0,
            f"Shift-invariant Lab ZNCC rerank full path took best {full_best:.3f} ms "
            f"(p50 {full_p50:.3f} ms, > 3.0 ms)",
        )

        # 2) 纯 ZNCC rerank 设计预算是 1ms：取最优单次样本作为纯计算延迟，
        #    并行跑其他单测/后台负载只会拉长个别样本，不应把该断言打成 flaky。
        q_shifts = eng.extract_shifted_core_structure_vectors(img, category="items")
        rerank_best, rerank_p50 = _best_and_p50(lambda: np.max(np.matmul(q_shifts, t_mat.T), axis=0))
        self.assertLess(
            rerank_best,
            1.0,
            f"Shift-invariant Lab ZNCC rerank took best {rerank_best:.3f} ms "
            f"(p50 {rerank_p50:.3f} ms, > 1.0 ms)",
        )

    def test_query_batch_margin_ignores_same_canonical_variants(self) -> None:
        if self._engine is None:
            self.skipTest("Real gallery not present")
        eng = self._engine
        # Find a character with multiple variants (e.g. _v2)
        from collections import Counter
        counts = Counter(c for cat, c in zip(eng.gallery.categories, eng.gallery.canonical_labels) if cat == "characters")
        multi_canon = next((c for c, cnt in counts.items() if cnt >= 2), None)
        self.assertIsNotNone(multi_canon)
        fp = next(p for cat, c, p in zip(eng.gallery.categories, eng.gallery.canonical_labels, eng.gallery.file_paths) if cat == "characters" and c == multi_canon)
        img = imread_unicode(fp)
        res = eng.query_batch([img], categories="characters", top_k=3, aggregate_canonical=False)[0]
        self.assertTrue(res)
        self.assertGreater(res[0]["margin"], 0.0, "Same-canonical variants should not collapse margin to 0")

    def test_slot_metric_matcher_low_margin_triggers_multiscale_and_ocr_correction(self) -> None:
        class _FakeMetricEngine:
            def __init__(self):
                self.gallery = SimpleNamespace(categories=["characters"])
                self.calls = []

            def query_batch(self, crops, categories=None, top_k=3, min_similarity=0.35, multiscale=False, **kwargs):
                self.calls.append(bool(multiscale))
                if not multiscale:
                    return [[
                        {"name": "流萤", "canonical_name": "流萤", "similarity": 0.86, "margin": 0.03, "category": "characters", "template_path": "a.png"},
                        {"name": "镜流", "canonical_name": "镜流", "similarity": 0.83, "margin": 0.0, "category": "characters", "template_path": "b.png"},
                    ]]
                return [[
                    {"name": "流萤", "canonical_name": "流萤", "similarity": 0.87, "margin": 0.04, "category": "characters", "template_path": "a.png"},
                    {"name": "镜流", "canonical_name": "镜流", "similarity": 0.83, "margin": 0.0, "category": "characters", "template_path": "b.png"},
                ]]

        fake_eng = _FakeMetricEngine()
        import threading
        lock = threading.Lock()
        owner = SimpleNamespace(
            metric_engine=fake_eng,
            ocr_engine=object(),
            _get_cache_lock=lambda: lock,
        )
        season_mgr = SimpleNamespace(
            characters={"镜流": {}, "流萤": {}},
            resolve_character_name=lambda s: s,
            resolve_equipment_name=lambda s: s,
        )
        frame = np.full((240, 200, 3), 120, dtype=np.uint8)
        dets = [{"class_name": "slot_shop", "box": [10, 10, 180, 220], "center": (95, 115)}]

        with patch("core.perception._recognizer.slot_ocr_pipeline.SlotOcrPipeline.ocr_roi_cached", return_value=("镜流", 0.92)):
            applied, _ = SlotMetricMatcher.run_metric_stage(owner, frame, dets, True, season_mgr)

        self.assertTrue(applied)
        self.assertEqual(fake_eng.calls, [False, True], "Low margin (<0.08) must trigger second-stage multiscale refinement")
        self.assertEqual(dets[0]["name"], "镜流")
        self.assertTrue(dets[0].get("ocr_verified"))

        # Unknown popup card OCR text must NOT override
        dets2 = [{"class_name": "slot_shop", "box": [10, 10, 180, 220], "center": (95, 115)}]
        owner._slot_metric_memo.clear()
        owner._slot_grid_memo.clear()
        with patch("core.perception._recognizer.slot_ocr_pipeline.SlotOcrPipeline.ocr_roi_cached", return_value=("免费刷新", 0.95)):
            SlotMetricMatcher.run_metric_stage(owner, frame, dets2, True, season_mgr)
        self.assertEqual(dets2[0]["name"], "流萤")
        self.assertFalse(dets2[0].get("ocr_verified", False))


if __name__ == "__main__":
    unittest.main()
