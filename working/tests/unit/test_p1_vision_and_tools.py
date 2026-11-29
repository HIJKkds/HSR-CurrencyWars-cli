# -*- coding: utf-8 -*-
"""
tests/unit/test_p1_vision_and_tools.py - H1 视觉与训练工具收口批次单元测试

覆盖：
1. train_weighted: small_target_boost=1.12, (48/1280)^2*img_area 等效面积阈值, focal_gamma=0.5,
   长尾×业务关键度权重, reports/yolo_per_class.json 逐类导出（含缺失类）, train.py/train_incremental.py 统一入口；
2. select_ort_providers 统一路由与 DeepMetric/RapidOCR 复用；
3. 商店卡 match_quality 出口 (cos_top1/cos_gap/backend/uncertain) 与 cos_gap/uncertain 驱动 OCR 门控；
4. gallery_meta*.json 的 model_sha256 + input_size 写入校验与旧版 meta 温和兼容；
5. season_harvester 双端统一导入与 characters/ 路径修正、slot_randomizer 复用 image_io、eval_vision_stratified。
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

_WORKING_ROOT = Path(__file__).resolve().parents[2]
_YOLO_ROOT = _WORKING_ROOT.parent / "YOLO"
for _p in (str(_YOLO_ROOT), str(_WORKING_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _DummyDetectHead(nn.Module):
    def __init__(self, nc: int = 15, reg_max: int = 16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.stride = torch.tensor([8.0, 16.0, 32.0])


class _DummyYoloModel(nn.Module):
    def __init__(self, nc: int = 15, reg_max: int = 16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        self.model = [None, _DummyDetectHead(nc, reg_max)]
        self.args = types.SimpleNamespace(box=7.5, cls=0.6, dfl=1.5)
        self.dummy_param = nn.Parameter(torch.zeros(1))


def _make_preds_and_batch(nc: int = 15, reg_max: int = 16, box_wh=(0.02, 0.02), cls_id: int = 0):
    # imgsz = 160x160 (20x20, 10x10, 5x5 -> 525 anchors)
    feats = [
        torch.zeros(1, 16, 20, 20),
        torch.zeros(1, 16, 10, 10),
        torch.zeros(1, 16, 5, 5),
    ]
    n_anchors = 400 + 100 + 25
    boxes = torch.zeros(1, reg_max * 4, n_anchors, dtype=torch.float32, requires_grad=True)
    scores = torch.zeros(1, nc, n_anchors, dtype=torch.float32, requires_grad=True)
    preds = {"feats": feats, "boxes": boxes, "scores": scores}
    batch = {
        "batch_idx": torch.tensor([0.0], dtype=torch.float32),
        "cls": torch.tensor([[float(cls_id)]], dtype=torch.float32),
        "bboxes": torch.tensor([[0.5, 0.5, box_wh[0], box_wh[1]]], dtype=torch.float32),
    }
    return preds, batch


# =======================================================================
# 1. YOLO 训练超参纠偏、长尾×业务权重、逐类报告与入口整合
# =======================================================================
class TestYoloTrainingFixes:
    def test_defaults_and_small_target_area_threshold(self):
        from training.train_weighted import (
            CustomWeightedDetectionLoss,
            DEFAULT_FOCAL_GAMMA,
            DEFAULT_SMALL_TARGET_BOOST,
            SMALL_TARGET_AREA_RATIO,
            compute_small_target_area_threshold,
        )

        assert DEFAULT_SMALL_TARGET_BOOST == pytest.approx(1.12)
        assert DEFAULT_FOCAL_GAMMA == pytest.approx(0.5)
        assert SMALL_TARGET_AREA_RATIO == pytest.approx((48.0 / 1280.0) ** 2)
        assert compute_small_target_area_threshold(1280 * 1280) == pytest.approx(48.0 * 48.0)

        model = _DummyYoloModel(nc=15)
        crit_default = CustomWeightedDetectionLoss(model=model)
        assert crit_default.small_target_boost == pytest.approx(1.12)
        assert crit_default.focal_gamma == pytest.approx(0.5)

        # 对比测试: 0.025*0.025=0.000625 < (48/1280)^2=0.00140625 (小目标应受 boost 影响)
        # 0.10*0.10=0.01 >= 0.00140625 (旧 0.03 阈值会误判为小目标, 新阈值不再误判)
        crit_base = CustomWeightedDetectionLoss(model=model, small_target_boost=1.0)
        crit_boost = CustomWeightedDetectionLoss(model=model, small_target_boost=2.5)

        p_small_1, b_small_1 = _make_preds_and_batch(box_wh=(0.025, 0.025))
        p_small_2, b_small_2 = _make_preds_and_batch(box_wh=(0.025, 0.025))
        _, l_small_base, _ = crit_base.get_assigned_targets_and_loss(p_small_1, b_small_1)
        _, l_small_boost, _ = crit_boost.get_assigned_targets_and_loss(p_small_2, b_small_2)
        assert float(l_small_boost[0].item()) > float(l_small_base[0].item())

        p_med_1, b_med_1 = _make_preds_and_batch(box_wh=(0.10, 0.10))
        p_med_2, b_med_2 = _make_preds_and_batch(box_wh=(0.10, 0.10))
        _, l_med_base, _ = crit_base.get_assigned_targets_and_loss(p_med_1, b_med_1)
        _, l_med_boost, _ = crit_boost.get_assigned_targets_and_loss(p_med_2, b_med_2)
        assert abs(float(l_med_boost[0].item()) - float(l_med_base[0].item())) < 1e-6

    def test_long_tail_times_business_criticality_weights(self):
        from training.train_weighted import compute_long_tail_biz_weights

        freqs = {0: 100, 1: 100, 7: 100, 8: 25, 9: 4}
        biz = {0: 1.6, 7: 1.15, 8: 1.25}
        w = compute_long_tail_biz_weights(nc=10, class_freqs=freqs, biz_multipliers=biz)
        assert w.shape == (10,)
        assert abs(float(w.mean().item()) - 1.0) < 1e-5
        # 同频次 100 下，业务关键度 1.6x > 1.0x
        assert abs(float(w[0].item()) / float(w[1].item()) - 1.6) < 1e-5
        # 长尾类 9 (freq=4) 相对类 1 (freq=100): (4^-0.5)/(100^-0.5) = 5.0
        assert abs(float(w[9].item()) / float(w[1].item()) - 5.0) < 1e-5
        # 叠乘: 类 8 (freq=25, biz=1.25) 相对类 1 (freq=100, biz=1.0): 2.0 * 1.25 = 2.5
        assert abs(float(w[8].item()) / float(w[1].item()) - 2.5) < 1e-5

    def test_export_per_class_metrics_includes_missing_classes(self, tmp_path: Path):
        from training.trainer_common import export_per_class_metrics

        class_names = {0: "btn_battle", 1: "btn_refresh", 2: "drop_mineral"}
        # 模拟 ap_class_index 跳过了 class 1 (btn_refresh)
        fake_metrics = types.SimpleNamespace(
            box=types.SimpleNamespace(
                ap_class_index=np.array([0, 2]),
                p=np.array([0.92, 0.75]),
                r=np.array([0.88, 0.60]),
                ap50=np.array([0.94, 0.70]),
                ap=np.array([0.78, 0.50]),
                mp=0.835,
                mr=0.74,
                map50=0.82,
                map=0.64,
            ),
            speed={"inference": 12.34},
        )
        out_json = tmp_path / "reports" / "yolo_per_class.json"
        report = export_per_class_metrics(fake_metrics, class_names=class_names, output_path=out_json)
        assert out_json.is_file()
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert loaded["num_classes"] == 3
        assert loaded["missing_classes"] == ["btn_refresh"]
        assert len(loaded["per_class"]) == 3
        assert loaded["per_class"][1]["class_name"] == "btn_refresh"
        assert loaded["per_class"][1]["present_in_val"] is False
        assert loaded["per_class"][1]["map50"] == 0.0
        assert report["per_class"][0]["precision"] == pytest.approx(0.92)

    def test_train_modes_and_incremental_forwarding(self, monkeypatch):
        import training.train as unified_train
        import training.train_incremental as inc_train

        calls = []
        monkeypatch.setattr(unified_train, "run_training", lambda **kw: calls.append(kw))

        unified_train.main(["--mode", "weighted", "--epochs", "40", "--batch", "4"])
        unified_train.main(["--mode", "full", "25", "6"])
        inc_train.main(["15", "4", "--imgsz", "960"])

        assert calls[0]["mode"] == "weighted" and calls[0]["epochs"] == 40 and calls[0]["batch_size"] == 4
        assert calls[1]["mode"] == "full" and calls[1]["epochs"] == 25 and calls[1]["batch_size"] == 6
        assert calls[2]["mode"] == "inc" and calls[2]["epochs"] == 15 and calls[2]["batch_size"] == 4 and calls[2]["imgsz"] == 960


# =======================================================================
# 2. select_ort_providers 统一路由与视觉引擎复用
# =======================================================================
class TestOrtProvidersUnification:
    def test_select_ort_providers_matrix(self, monkeypatch):
        import core.infra.ort_providers as ort_mod

        avail = ["CUDAExecutionProvider", "DmlExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider"]
        monkeypatch.setattr(ort_mod, "_is_cuda_ort_usable", lambda available_providers=None: False)

        # CUDA 不可用时，auto/cuda 自动跳过 CUDA 并回落 DML -> OpenVINO -> CPU
        assert ort_mod.select_ort_providers("auto", available_providers=avail) == [
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
        assert ort_mod.select_ort_providers("cpu", available_providers=avail) == [
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
        assert ort_mod.select_ort_providers("dml", available_providers=avail) == [
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
        assert ort_mod.select_ort_providers("cuda", use_cuda=False, available_providers=avail) == [
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]

        # CUDA 可用时优先 CUDA
        monkeypatch.setattr(ort_mod, "_is_cuda_ort_usable", lambda available_providers=None: True)
        assert ort_mod.select_ort_providers("cuda:0", available_providers=avail)[0] == "CUDAExecutionProvider"

    def test_ocr_and_metric_engines_delegate_to_select_ort_providers(self, monkeypatch):
        import core.infra.ort_providers as ort_mod
        from deep_metric.metric_engine import DeepMetricEngine
        from rapid_ocr.ocr_engine import RapidOCREngine

        monkeypatch.setattr(
            ort_mod,
            "select_ort_providers",
            lambda device="auto", use_cuda=None, **kw: ["DmlExecutionProvider", "CPUExecutionProvider"] if device != "cpu" else ["CPUExecutionProvider"],
        )
        use_cuda, dev = RapidOCREngine._resolve_runtime_cuda(device="cuda", use_cuda=True)
        assert (use_cuda, dev) == (False, "cpu")
        assert RapidOCREngine._resolve_runtime_dml(device="auto", use_cuda=False) is True
        assert RapidOCREngine._resolve_runtime_dml(device="cpu", use_cuda=False) is False

        fn = DeepMetricEngine._import_select_ort_providers()
        assert fn is ort_mod.select_ort_providers


# =======================================================================
# 3. 商店卡 match_quality 出口与 cos_gap 驱动 OCR 门控
# =======================================================================
class TestShopMatchQualityAndOcrGate:
    def test_should_verify_shop_nameplate_gate_rules(self):
        from core.perception._recognizer.slot_ocr_pipeline import SlotOcrPipeline, should_verify_shop_nameplate

        # 高置信且 cos_gap 充足，即便 similarity=0.92 (<0.96) 也不应触发无效 OCR
        confident_mq = {"cos_top1": 0.59, "cos_gap": 0.16, "backend": "arcface_onnx", "uncertain": False}
        assert should_verify_shop_nameplate(confident_mq, sim=0.92, margin=0.14) is False
        assert SlotOcrPipeline.should_verify_shop_nameplate(confident_mq, sim=0.92, margin=0.14) is False

        # uncertain=True 或 cos_gap 偏低区间应触发 OCR 复核
        uncertain_mq = {"cos_top1": 0.49, "cos_gap": 0.14, "backend": "arcface_onnx", "uncertain": True}
        low_gap_mq = {"cos_top1": 0.56, "cos_gap": 0.06, "backend": "arcface_onnx", "uncertain": False}
        dm_low_gap_mq = {"cos_top1": 0.78, "cos_gap": 0.05, "backend": "deep_metric", "uncertain": False}
        assert should_verify_shop_nameplate(uncertain_mq) is True
        assert should_verify_shop_nameplate(low_gap_mq) is True
        assert should_verify_shop_nameplate(dm_low_gap_mq) is True

    def test_run_metric_stage_exports_match_quality_and_gates_ocr(self, monkeypatch):
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        class _FakeArcFace:
            def __init__(self, cands):
                self._cands = cands

            def classify(self, crops, slot_class="slot_shop", top_k=3, min_prob=0.0):
                return [self._cands for _ in crops]

        class _FakeOcr:
            def __init__(self):
                self.calls = 0

            def recognize_roi(self, *a, **k):
                self.calls += 1
                return ("砂金", 0.95)

        class _FakeSeason:
            characters = {"砂金": {}, "流萤": {}}
            def resolve_character_name(self, name):
                return "砂金" if name in ("sj", "砂金") else "流萤"
            def resolve_equipment_name(self, name):
                return name

        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        box = [100, 100, 220, 260]
        season = _FakeSeason()

        # Case A: ArcFace 高置信且 cos_gap=0.18 (cal_sim=0.92 < 0.96) -> uncertain=False, 不触发 OCR
        ocr_a = _FakeOcr()
        owner_a = types.SimpleNamespace(
            metric_engine=None,
            arcface_classifier=_FakeArcFace([
                {"code": "sj", "name": "砂金", "category": "characters", "prob": 0.99, "margin": 0.98, "cos": 0.58, "cos_gap": 0.18, "calibrated_sim": 0.92},
                {"code": "ly", "name": "流萤", "category": "characters", "prob": 0.01, "cos": 0.40, "cos_gap": 0.0, "calibrated_sim": 0.25},
            ]),
            ocr_engine=ocr_a,
            _lock=threading.RLock(),
        )
        owner_a._get_cache_lock = lambda: owner_a._lock
        det_a = [{"class_name": "slot_shop", "box": box, "center": (160, 180)}]
        applied_a, _ = SlotMetricMatcher.run_metric_stage(owner_a, frame, det_a, True, season)
        assert applied_a is True
        assert det_a[0]["match_quality"] == {
            "cos_top1": 0.58,
            "cos_gap": 0.18,
            "backend": "arcface_onnx",
            "uncertain": False,
        }
        assert ocr_a.calls == 0

        # Case B: cos_gap=0.05 偏低 -> uncertain=True, 必须触发名牌 OCR 复核
        ocr_b = _FakeOcr()
        owner_b = types.SimpleNamespace(
            metric_engine=None,
            arcface_classifier=_FakeArcFace([
                {"code": "ly", "name": "流萤", "category": "characters", "prob": 0.72, "margin": 0.44, "cos": 0.49, "cos_gap": 0.05, "calibrated_sim": 0.52},
                {"code": "sj", "name": "砂金", "category": "characters", "prob": 0.28, "cos": 0.44, "cos_gap": 0.0, "calibrated_sim": 0.30},
            ]),
            ocr_engine=ocr_b,
            _lock=threading.RLock(),
        )
        owner_b._get_cache_lock = lambda: owner_b._lock
        det_b = [{"class_name": "slot_shop", "box": box, "center": (160, 180)}]
        applied_b, _ = SlotMetricMatcher.run_metric_stage(owner_b, frame, det_b, True, season)
        assert applied_b is True
        assert det_b[0]["match_quality"]["uncertain"] is True
        assert det_b[0]["match_quality"]["cos_gap"] == pytest.approx(0.05)
        assert ocr_b.calls == 1
        assert det_b[0]["ocr_verified"] is True
        assert det_b[0]["name"] == "砂金"


# =======================================================================
# 4. gallery_meta*.json 指纹 (model_sha256 + input_size) 写入与校验
# =======================================================================
class TestGalleryMetaFingerprint:
    def test_gallery_meta_model_sha256_input_size_and_legacy_compat(self, tmp_path: Path, caplog):
        from deep_metric.metric_engine import AssetGallery
        from utils.image_io import imwrite_unicode

        gal_dir = tmp_path / "gallery"
        chars_dir = gal_dir / "characters"
        chars_dir.mkdir(parents=True)
        p_img = chars_dir / "砂金.png"
        assert imwrite_unicode(p_img, np.full((32, 32, 3), 180, dtype=np.uint8))

        gal = AssetGallery(
            gal_dir,
            embedding_dim=16,
            cache_prefix="dinov2",
            model_sha256="sha_v1",
            input_size=(224, 224),
        )
        gal.features = np.ones((1, 16), dtype=np.float32)
        gal.labels = ["砂金"]
        gal.canonical_labels = ["砂金"]
        gal.categories = ["characters"]
        gal.file_paths = [str(p_img.resolve())]
        gal.mtimes = {str(p_img.resolve()): p_img.stat().st_mtime}
        gal.save_cache()

        meta = json.loads((gal_dir / "gallery_meta_dinov2.json").read_text(encoding="utf-8"))
        assert meta["model_sha256"] == "sha_v1"
        assert meta["input_size"] == [224, 224]
        assert gal.is_cache_valid() is True

        # model_sha256 变更 -> 缓存失效
        gal_new_sha = AssetGallery(gal_dir, embedding_dim=16, cache_prefix="dinov2", model_sha256="sha_v2", input_size=(224, 224))
        assert gal_new_sha.is_cache_valid() is False

        # input_size 变更 -> 缓存失效
        gal_new_sz = AssetGallery(gal_dir, embedding_dim=16, cache_prefix="dinov2", model_sha256="sha_v1", input_size=(128, 128))
        assert gal_new_sz.is_cache_valid() is False

        # 旧版 meta 文件缺少 model_sha256 / input_size -> 温和警告并按需刷新，load_cache 不崩溃
        meta.pop("model_sha256")
        meta.pop("input_size")
        (gal_dir / "gallery_meta_dinov2.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        with caplog.at_level("WARNING"):
            assert gal.is_cache_valid() is False
            assert gal.load_cache() is True
        assert any("缺少" in rec.message for rec in caplog.records)


# =======================================================================
# 5. 工具收敛：season_harvester、slot_randomizer 与 eval_vision_stratified
# =======================================================================
class TestToolConvergence:
    def test_season_harvester_unified_import_and_no_characters_high(self, tmp_path: Path, monkeypatch):
        from tools.season_harvester import SeasonHarvester as WorkingHarvester, _match_candidate_name
        from utils.image_io import imwrite_unicode

        yolo_h_path = _YOLO_ROOT / "tools" / "season_harvester.py"
        spec = importlib.util.spec_from_file_location("test_yolo_harvester_direct", yolo_h_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert WorkingHarvester.__name__ == mod.SeasonHarvester.__name__
        assert _match_candidate_name("商店流萤", {"流萤"}) == "流萤"

        # 验证 harvest() 写向 characters/ 与 characters_low/，绝不再创建 characters_high/
        src_dir = tmp_path / "shots"
        out_dir = tmp_path / "gallery_out"
        src_dir.mkdir()
        imwrite_unicode(src_dir / "frame1.png", np.full((300, 400, 3), 100, dtype=np.uint8))

        harvester = WorkingHarvester(season_dir=tmp_path / "season")
        harvester.season_mgr = types.SimpleNamespace(
            manifest=types.SimpleNamespace(characters={"流萤": {}, "砂金": {}}, equipment={}),
            resolve_character_name=lambda s: s,
            resolve_equipment_name=lambda s: s,
        )

        class _FakeTensorVal:
            def __init__(self, v): self._v = v
            def item(self): return self._v

        class _FakeBox:
            def __init__(self, cls_id, xyxy, conf=0.9):
                self.cls = [_FakeTensorVal(cls_id)]
                self.xyxy = [[_FakeTensorVal(x) for x in xyxy]]
                self.conf = [_FakeTensorVal(conf)]

        class _FakeYolo:
            def __init__(self, *_a, **_k): pass
            def __call__(self, *_a, **_k):
                return [types.SimpleNamespace(boxes=[
                    _FakeBox(7, [10, 10, 120, 180], conf=0.95),   # slot_shop -> characters/
                    _FakeBox(6, [150, 10, 260, 180], conf=0.95),  # slot_bench -> characters_low/
                ])]

        class _FakeOcr:
            def detect_and_recognize(self, crop):
                # 左侧 slot_shop 与右侧 slot_bench 分别返回不同角色名
                return [{"text": "流萤" if crop.shape[1] == 110 else "砂金"}], 1.0

        import ultralytics
        import core.perception.ocr_engine as working_ocr_facade
        monkeypatch.setattr(ultralytics, "YOLO", _FakeYolo)
        monkeypatch.setattr(working_ocr_facade, "RapidOCREngine", _FakeOcr)

        saved = harvester.harvest(src_dir, output_dir=out_dir)
        assert saved == 2
        assert not (out_dir / "characters_high").exists()
        assert list((out_dir / "characters").glob("*.png"))
        assert list((out_dir / "characters_low").glob("*.png"))

    def test_slot_randomizer_uses_image_io(self, tmp_path: Path):
        sys.path.insert(0, str(_YOLO_ROOT / "deep_metric"))
        import slot_randomizer
        from utils.image_io import imread_unicode as shared_imread, imwrite_unicode

        assert slot_randomizer._shared_imread_unicode is shared_imread
        u_path = tmp_path / "中文目录" / "测试卡图.png"
        img = np.full((24, 24, 3), 160, dtype=np.uint8)
        assert imwrite_unicode(u_path, img)
        loaded = slot_randomizer.imread_unicode(u_path)
        assert loaded is not None and np.array_equal(loaded, img)

    def test_eval_vision_stratified_outputs_json(self, tmp_path: Path):
        from tools.eval_vision_stratified import evaluate_directory
        from utils.image_io import imwrite_unicode

        img_dir = tmp_path / "offline_shots"
        img_dir.mkdir()
        imwrite_unicode(img_dir / "a.png", np.full((120, 200, 3), 90, dtype=np.uint8))
        imwrite_unicode(img_dir / "b.png", np.full((120, 200, 3), 110, dtype=np.uint8))

        class _StubRecognizer:
            def recognize(self, frame, run_ocr=True, run_metric=True):
                return {
                    "resolution": (200, 120),
                    "timing_ms": {"yolo_ms": 10.0, "metric_ms": 4.0, "ocr_ms": 2.0},
                    "detections": [
                        {
                            "class_name": "slot_shop",
                            "name": "砂金",
                            "is_empty": False,
                            "similarity": 0.94,
                            "ocr_verified": False,
                            "match_quality": {"cos_top1": 0.58, "cos_gap": 0.16, "backend": "arcface_onnx", "uncertain": False},
                        },
                        {
                            "class_name": "slot_bench",
                            "name": "empty",
                            "is_empty": True,
                            "similarity": 0.0,
                        },
                        {"class_name": "btn_battle", "name": ""},
                    ],
                }

        out_json = tmp_path / "eval_out.json"
        report = evaluate_directory(img_dir, recognizer=_StubRecognizer(), output_json=out_json)
        assert out_json.is_file()
        assert report["summary"]["processed_frames"] == 2
        assert report["per_class_box_counts"]["slot_shop"]["total_boxes"] == 2
        assert report["per_class_box_counts"]["btn_battle"]["mean_boxes_per_frame"] == 1.0
        assert report["slot_quality"]["slot_shop"]["non_empty_slots"] == 2
        assert report["slot_quality"]["slot_shop"]["match_quality_stats"]["uncertain_rate"] == 0.0
        assert report["slot_quality"]["slot_bench"]["empty_slots"] == 2
