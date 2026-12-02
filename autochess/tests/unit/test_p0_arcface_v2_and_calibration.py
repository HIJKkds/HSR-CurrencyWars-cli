# -*- coding: utf-8 -*-
"""
tests/unit/test_p0_arcface_v2_and_calibration.py
=================================================
P0-2 (BUG-METRIC-01 + BUG-METRIC-02 + §3.2) 全链路单元测试与 1-step 构图冒烟测试：
  1. specials 闭集 taxonomy 与 exclude_empty_from_closed_set (兼容 v1 179 类);
  2. Sub-center ArcFace (K=3) + AdaFace 质量自适应 margin 前向/反向冒烟;
  3. 64x64 独立空槽二分类头 EmptySlotClassifier 前向/反向 + ONNX 导出冒烟;
  4. k-center (K=4) 多原型提取与原子落盘;
  5. arcface_onnx 废除 [0.88, 0.995] 硬标定、逻辑回归校准、三级决策、specials 打标、
     64x64 空槽头加载/回退与全槽位单次 Batch Forward + IOBinding;
  6. slot_metric_matcher 按 backend 拆分门限 (DeepMetric 0.38 不判空)、specials 跳过重排、MAD<2.5;
  7. slot_temporal_tracker 基于 cos_gap>=0.10 & prob>=0.90 防单帧跳变;
  8. metric_engine 有界乘性重排 + CIELAB a/b + 8x8 Sobel-HOG 描述子;
  9. LiveGameRecognizer warmup=True 真正执行 2 次零张量预热;
 10. fit_openset_calibration 逻辑回归拟合 ECE/AUROC 与候选导出绝不污染生产模型。
"""
from __future__ import annotations

import json
import math
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
import torch

_WORKING_ROOT = Path(__file__).resolve().parents[2]
_YOLO_ROOT = _WORKING_ROOT.parent / "YOLO"
_DM_ROOT = _YOLO_ROOT / "deep_metric"
for _p in (str(_DM_ROOT), str(_YOLO_ROOT), str(_WORKING_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# =======================================================================
# 1. Taxonomy: specials 闭集 + exclude_empty_from_closed_set + v1 兼容
# =======================================================================
class TestTaxonomyV2:
    def test_special_clickable_codes_removed_from_excluded_and_sliced(self, tmp_path: Path):
        from arcface_taxonomy import (
            EXCLUDED_CODES,
            MODELS_DIR,
            SPECIAL_CATEGORY,
            SPECIAL_ITEM_CODES,
            build_taxonomy,
            is_special_clickable_code,
            load_or_build_taxonomy,
        )

        assert "jjwzx" not in EXCLUDED_CODES
        assert "jywzx" not in EXCLUDED_CODES
        for code in ("jjwzx", "jywzx", "xhmd", "1fpys", "2fpys", "3fpys", "4fpys", "5fpys"):
            assert code in SPECIAL_ITEM_CODES
            assert is_special_clickable_code(code) is True
        assert is_special_clickable_code("进阶武装箱") is True
        assert is_special_clickable_code("zgnqg") is False

        tax_v2 = build_taxonomy(exclude_empty_from_closed_set=True)
        slices = tax_v2.slices()
        assert len(slices["empty"]) == 0, "v2 闭集不得包含 empty"
        assert len(tax_v2.empty_views) >= 1, "empty_views 池必须保留给 64x64 空槽头"
        special_codes = {tax_v2.classes[i].code for i in slices[SPECIAL_CATEGORY]}
        assert {"jjwzx", "jywzx"}.issubset(special_codes)
        for i in slices[SPECIAL_CATEGORY]:
            assert tax_v2.classes[i].category == "specials"
        # specials 不得污染 characters 切片
        assert not (set(slices["characters"]) & set(slices[SPECIAL_CATEGORY]))

        # 生产 class_index.json 兼容性校验：
        # v1（179 类）把 empty 作为闭集类；v2 起 empty 移入 64x64 空槽头 empty_views，不再占用闭集类。
        prod_idx = MODELS_DIR / "class_index.json"
        if prod_idx.is_file():
            tax_prod = load_or_build_taxonomy(prod_idx)
            s_prod = tax_prod.slices()
            if any(c.code == "empty" for c in tax_prod.classes):
                assert len(s_prod["empty"]) == 1
                assert s_prod["specials"] == []
            else:
                assert len(s_prod["empty"]) == 0
                assert len(tax_prod.empty_views) >= 1

    def test_gallery_specials_folder_auto_ingested(self, tmp_path: Path):
        from arcface_taxonomy import SPECIAL_CATEGORY, build_taxonomy
        from utils.image_io import imwrite_unicode

        gal = tmp_path / "gallery"
        wk = tmp_path / "working"
        (gal / "characters").mkdir(parents=True)
        (gal / "characters_low").mkdir(parents=True)
        (gal / "items").mkdir(parents=True)
        (gal / "specials").mkdir(parents=True)
        (wk / "data").mkdir(parents=True)
        (gal / "character_alias.json").write_text(
            json.dumps({"syq": "三月七", "jjwzx": "进阶武装箱", "xhmd": "星徽秘典", "1fpys": "1费聘用书"}, ensure_ascii=False),
            encoding="utf-8",
        )
        (wk / "data" / "characters.json").write_text(
            json.dumps([{"id": "C01", "name": "三月七"}], ensure_ascii=False),
            encoding="utf-8",
        )
        img = np.full((32, 32, 3), 150, dtype=np.uint8)
        assert imwrite_unicode(gal / "characters" / "syq.png", img)
        assert imwrite_unicode(gal / "characters_low" / "jjwzx.png", img)
        assert imwrite_unicode(gal / "specials" / "xhmd.png", img)
        assert imwrite_unicode(gal / "specials" / "1fpys.png", img)

        tax = build_taxonomy(gallery_dir=gal, working_dir=wk, exclude_empty_from_closed_set=True)
        sp_codes = {tax.classes[i].code: tax.classes[i].name for i in tax.slices()[SPECIAL_CATEGORY]}
        assert sp_codes == {"1fpys": "1费聘用书", "jjwzx": "进阶武装箱", "xhmd": "星徽秘典"}


# =======================================================================
# 2. Sub-center ArcFace (K=3) + AdaFace + EmptySlotClassifier + K-center
# =======================================================================
class TestArcFaceModelV2AndEmptyHead:
    def test_subcenter_adaface_forward_backward_and_adaptive_margin(self):
        from arcface_model import ArcFaceSlotNet, SubCenterArcMarginProduct

        net = ArcFaceSlotNet(
            num_classes=12,
            backbone="mobilenet_v3_small",
            embed_dim=64,
            pretrained=False,
            sub_centers=3,
            adaface=True,
        )
        assert isinstance(net.head, SubCenterArcMarginProduct)
        assert net.head.weight.shape == (12, 3, 64)

        x = torch.randn(4, 3, 64, 64)
        y = torch.tensor([0, 3, 7, 11], dtype=torch.long)
        net.train()
        logits_tr, emb_tr = net(x, y)
        assert logits_tr.shape == (4, 12)
        assert emb_tr.shape == (4, 64)
        norms_unit = torch.norm(emb_tr, dim=1)
        assert torch.allclose(norms_unit, torch.ones(4), atol=1e-4)

        loss = torch.nn.functional.cross_entropy(logits_tr, y)
        loss.backward()
        assert net.head.weight.grad is not None and torch.isfinite(net.head.weight.grad).all()

        # 验证 AdaFace 自适应 margin: 低范数 (低质量) 样本得到更小角度间隔, 高范数更严格
        net.head.eval()
        net.head.batch_mean.fill_(20.0)
        net.head.batch_std.fill_(3.0)
        m_eff = net.head.compute_adaptive_margins(torch.tensor([[12.0], [28.0]]))
        assert float(m_eff[0, 0]) < float(m_eff[1, 0])

        # 推理模式 (labels=None) 仅走 max_k cos * s
        net.eval()
        with torch.no_grad():
            logits_inf, _ = net(x)
        assert logits_inf.shape == (4, 12)

    def test_empty_slot_classifier_forward_backward_and_onnx_export(self, tmp_path: Path):
        import onnxruntime as ort
        from arcface_model import EmptySlotClassifier, EmptySlotInferenceWrapper, count_parameters

        net = EmptySlotClassifier()
        assert count_parameters(net) < 50_000
        x = torch.randn(4, 3, 64, 64)
        y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        logits = net(x)
        assert logits.shape == (4, 2)
        torch.nn.functional.cross_entropy(logits, y).backward()

        net.eval()
        onnx_p = tmp_path / "empty_slot_head.onnx"
        torch.onnx.export(
            EmptySlotInferenceWrapper(net).eval(),
            torch.randn(1, 3, 64, 64),
            str(onnx_p),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        )
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        arr = np.random.randn(3, 3, 64, 64).astype(np.float32)
        with torch.no_grad():
            t_out = net(torch.from_numpy(arr)).numpy()
        o_out = sess.run(None, {"input": arr})[0]
        assert float(np.max(np.abs(t_out - o_out))) < 1e-4

    def test_kcenter_prototype_extraction_and_npz_save(self, tmp_path: Path):
        from arcface_model import greedy_kcenter_cosine, save_prototypes_npz

        rng = np.random.default_rng(42)
        # 构造 4 个明显聚类团的单位向量
        centers = np.eye(4, 16, dtype=np.float32)
        pts = np.vstack([c + rng.normal(0, 0.05, size=(6, 16)).astype(np.float32) for c in centers])
        protos = greedy_kcenter_cosine(pts, k=4)
        assert protos.shape == (4, 16)
        # 每个中心都应有原型与其高余弦匹配 (>0.90)
        sim_mat = protos @ centers.T
        assert np.all(sim_mat.max(axis=0) > 0.90)

        npz_p = save_prototypes_npz(
            {
                "prototypes": protos,
                "class_indices": np.array([0, 0, 0, 0], dtype=np.int64),
                "class_codes": np.array(["syq", "syq", "syq", "syq"]),
                "k": 4,
            },
            tmp_path / "arcface_prototypes.npz",
        )
        assert npz_p.is_file()


# =======================================================================
# 3. arcface_onnx: 废除硬标定 / 校准概率 / 三级决策 / specials / 空槽头 / 单次 Batch
# =======================================================================
def _export_dummy_v2_bundle(tmp_path: Path, *, include_empty_head: bool = True, calib_params=None):
    from arcface_model import (
        ArcFaceSlotNet,
        EmptySlotClassifier,
        EmptySlotInferenceWrapper,
        InferenceWrapper,
    )

    net = ArcFaceSlotNet(
        num_classes=4,
        backbone="mobilenet_v3_small",
        embed_dim=32,
        s=32.0,
        m=0.35,
        pretrained=False,
        sub_centers=3,
        adaface=True,
    ).eval()
    onnx_p = tmp_path / "arcface_slot_classifier.onnx"
    torch.onnx.export(
        InferenceWrapper(net).eval(),
        torch.randn(1, 3, 64, 64),
        str(onnx_p),
        input_names=["input"],
        output_names=["logits", "embedding"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
    )
    if include_empty_head:
        eh = EmptySlotClassifier().eval()
        torch.onnx.export(
            EmptySlotInferenceWrapper(eh).eval(),
            torch.randn(1, 3, 64, 64),
            str(tmp_path / "empty_slot_head.onnx"),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        )
        (tmp_path / "empty_slot_head_meta.json").write_text(
            json.dumps({"input_size": [64, 64], "empty_index": 1, "empty_threshold": 0.50}),
            encoding="utf-8",
        )
    meta = {
        "schema_version": "2.0",
        "input_size": [64, 64],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "embedding_dim": 32,
        "num_classes": 4,
        "class_names": ["syq", "kldl", "czbs", "jjwzx"],
        "class_display_names": ["三月七", "刻律德菈", "拆装扳手", "进阶武装箱"],
        "class_categories": ["characters", "characters", "items", "specials"],
        "class_roster_ids": ["C01", "C02", None, None],
        "category_slices": {
            "characters": [0, 1],
            "characters_low": [0, 1],
            "items": [2],
            "partners": [],
            "specials": [3],
            "empty": [],
            "all": [0, 1, 2, 3],
        },
        "arcface": {"s": 32.0, "m": 0.35, "sub_centers": 3, "adaface": True},
    }
    if calib_params is not None:
        meta["calibration_params"] = calib_params
    meta_p = tmp_path / "arcface_slot_classifier_meta.json"
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return onnx_p, meta_p


class TestArcFaceOnnxCalibrationAndBatching:
    def test_no_hardcoded_088_mapping_and_logistic_calibration_decisions(self, tmp_path: Path):
        from arcface_onnx import ArcFaceSlotClassifier

        calib = {
            "a": 8.0,
            "b": 5.0,
            "c": 0.5,
            "d": -4.5,
            "accept_prob": 0.85,
            "reject_prob": 0.40,
            "reject_cos_floor": 0.38,
        }
        onnx_p, meta_p = _export_dummy_v2_bundle(tmp_path, include_empty_head=True, calib_params=calib)
        clf = ArcFaceSlotClassifier(onnx_path=onnx_p, meta_path=meta_p)
        assert clf.empty_sess is not None
        assert clf.calibration_params is not None

        # 构造三组可控 logits 验证校准概率、三级决策与废除 [0.88, 0.995] 硬标定
        # row0: 高 cos_1=0.70, cos_gap=0.35, softmax_prob~1 -> accept
        # row1: 边缘 cos_1=0.50, cos_gap=0.05 -> p_in 处于 uncertain 区间 (不再被硬抬到 0.88!)
        # row2: 低 cos_1=0.22, cos_gap=0.02 -> reject
        logits = np.array(
            [
                [0.70 * 32.0, 0.35 * 32.0, -5.0, 0.20 * 32.0],
                [0.50 * 32.0, 0.45 * 32.0, -5.0, 0.10 * 32.0],
                [0.22 * 32.0, 0.20 * 32.0, -5.0, 0.05 * 32.0],
            ],
            dtype=np.float32,
        )
        rows = clf._postprocess_rows(
            logits,
            ["slot_bench", "slot_shop", "slot_bench"],
            top_k=2,
            empty_probs=np.array([0.05, 0.05, 0.05], dtype=np.float32),
        )
        r0, r1, r2 = rows[0][0], rows[1][0], rows[2][0]
        assert r0["decision"] == "accept"
        assert r0["calibrated_prob"] > 0.85
        assert r0["cos_top1"] == pytest.approx(0.70, abs=1e-3)
        assert r0["cos_gap"] == pytest.approx(0.35, abs=1e-3)
        assert r0["softmax_prob"] > 0.99

        assert r1["decision"] == "uncertain"
        assert 0.40 <= r1["calibrated_prob"] < 0.85
        # 必须彻底废除旧版 0.88 硬下界
        assert r1["calibrated_sim"] < 0.85

        assert r2["decision"] == "reject"
        assert r2["calibrated_prob"] < 0.40

    def test_single_batch_forward_across_heterogeneous_slots(self, tmp_path: Path):
        from arcface_onnx import ArcFaceSlotClassifier
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        onnx_p, meta_p = _export_dummy_v2_bundle(tmp_path, include_empty_head=False)
        clf = ArcFaceSlotClassifier(onnx_path=onnx_p, meta_path=meta_p)
        assert clf.empty_sess is None  # 缺少空槽头时优雅回退

        run_calls = []
        orig_run = clf.sess.run

        def spy_run(output_names, input_feed, *a, **kw):
            run_calls.append(len(input_feed[clf.input_name]))
            return orig_run(output_names, input_feed, *a, **kw)

        clf.sess.run = spy_run

        # 模拟一帧内含 slot_front, slot_bench, slot_shop, slot_item 四类混合槽位
        frame = np.random.randint(30, 220, (540, 960, 3), dtype=np.uint8)
        dets = [
            {"class_name": "slot_front", "box": [40, 40, 140, 140], "center": (90, 90)},
            {"class_name": "slot_bench", "box": [180, 40, 280, 140], "center": (230, 90)},
            {"class_name": "slot_shop", "box": [320, 40, 420, 140], "center": (370, 90)},
            {"class_name": "slot_item", "box": [460, 40, 560, 140], "center": (510, 90)},
        ]
        lock = threading.RLock()
        owner = types.SimpleNamespace(
            metric_engine=None,
            arcface_classifier=clf,
            ocr_engine=None,
            _get_cache_lock=lambda: lock,
        )
        season = types.SimpleNamespace(
            characters={"三月七": {}, "刻律德菈": {}},
            resolve_character_name=lambda s: s,
            resolve_equipment_name=lambda s: s,
        )
        applied, _ = SlotMetricMatcher.run_metric_stage(owner, frame, dets, True, season)
        assert applied is True
        assert len(run_calls) == 1, f"4 类混合槽位必须打包为 1 次 session.run, 实际调用 {len(run_calls)} 次"
        assert run_calls[0] == 4

    def test_iobinding_path_and_specials_skip_hero_rerank(self, tmp_path: Path):
        from arcface_onnx import ArcFaceSlotClassifier
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        onnx_p, meta_p = _export_dummy_v2_bundle(tmp_path, include_empty_head=True)
        clf = ArcFaceSlotClassifier(onnx_path=onnx_p, meta_path=meta_p, use_iobinding=True)
        crops = [np.full((64, 64, 3), 120, dtype=np.uint8) for _ in range(2)]
        res = clf.classify_batch_mixed(crops, ["slot_bench", "slot_item"], top_k=2)
        assert len(res) == 2

        # 验证命中 specials 切片 jjwzx 时: 打标 is_clickable_box=True, category='specials', 跳过英雄结构重排
        logits = np.array([[0.10 * 32.0, 0.12 * 32.0, -5.0, 0.72 * 32.0]], dtype=np.float32)
        sp_rows = clf._postprocess_rows(
            logits,
            ["slot_bench"],
            top_k=2,
            empty_probs=np.array([0.05], dtype=np.float32),
        )
        sp_top = sp_rows[0][0]
        assert sp_top["code"] == "jjwzx"
        assert sp_top["category"] == "specials"
        assert sp_top["is_clickable_box"] is True

        # 端到端通过 SlotMetricMatcher 验证跳过结构先验与时序锁
        class _StubSpecialArc:
            def classify_batch_mixed(self, crops, slot_classes, top_k=3, min_prob=0.0):
                return [
                    [
                        {
                            "code": "jjwzx",
                            "name": "进阶武装箱",
                            "category": "specials",
                            "is_clickable_box": True,
                            "prob": 0.99,
                            "softmax_prob": 0.99,
                            "margin": 0.98,
                            "cos": 0.72,
                            "cos_top1": 0.72,
                            "cos_gap": 0.45,
                            "calibrated_prob": 0.96,
                            "decision": "accept",
                            "empty_prob": 0.04,
                            "empty_head_empty": False,
                        }
                    ]
                    for _ in crops
                ]

        frame = np.random.randint(40, 210, (540, 960, 3), dtype=np.uint8)
        det = {"class_name": "slot_bench", "box": [100, 100, 220, 220], "center": (160, 160)}
        lock = threading.RLock()
        owner = types.SimpleNamespace(
            metric_engine=None,
            arcface_classifier=_StubSpecialArc(),
            ocr_engine=None,
            _get_cache_lock=lambda: lock,
        )
        season = types.SimpleNamespace(
            characters={"三月七": {}},
            resolve_character_name=lambda s: s,
            resolve_equipment_name=lambda s: s,
        )
        with mock.patch.object(SlotMetricMatcher, "apply_structural_and_temporal") as spy_rerank:
            SlotMetricMatcher.run_metric_stage(owner, frame, [det], True, season)
            assert spy_rerank.call_count == 0, "specials 命中不得进入角色结构先验重排"
        assert det["is_clickable_box"] is True
        assert det["category"] == "specials"
        assert det["name"] == "进阶武装箱"
        assert "star" not in det


# =======================================================================
# 4. 按 backend 拆分门限 + MAD 2.5 + 时序锁 cos_gap
# =======================================================================
class TestBackendThresholdsAndTemporalLock:
    def test_deep_metric_038_board_slot_not_marked_empty(self):
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        class _StubDM:
            gallery = types.SimpleNamespace(categories=("characters_low", "characters"))
            def query_batch(self, crops, **kwargs):
                return [
                    [
                        {
                            "name": "三月七",
                            "canonical_name": "三月七",
                            "similarity": 0.38,
                            "raw_similarity": 0.38,
                            "margin": 0.08,
                            "category": "characters_low",
                            "template_path": "syq.png",
                            "backend": "deep_metric",
                        }
                    ]
                    for _ in crops
                ]

        frame = np.random.randint(30, 220, (540, 960, 3), dtype=np.uint8)
        det = {"class_name": "slot_bench", "box": [100, 300, 220, 420], "center": (160, 360)}
        lock = threading.RLock()
        owner = types.SimpleNamespace(
            metric_engine=_StubDM(),
            arcface_classifier=None,
            ocr_engine=None,
            _get_cache_lock=lambda: lock,
        )
        season = types.SimpleNamespace(
            characters={"三月七": {}},
            resolve_character_name=lambda s: s,
            resolve_equipment_name=lambda s: s,
        )
        SlotMetricMatcher.run_metric_stage(owner, frame, [det], True, season)
        assert det["is_empty"] is False, "回退 DeepMetric 时 0.38 (>=0.35) 不得被误判为空槽"
        assert det["name"] == "三月七"

    def test_grid_memo_mad_threshold_tightened_to_2_5(self):
        from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher

        calls = []
        class _CountingDM:
            gallery = types.SimpleNamespace(categories=("characters_low",))
            def query_batch(self, crops, **kwargs):
                calls.append(len(crops))
                return [
                    [
                        {
                            "name": "三月七" if len(calls) == 1 else "刻律德菈",
                            "canonical_name": "三月七" if len(calls) == 1 else "刻律德菈",
                            "similarity": 0.85,
                            "margin": 0.20,
                            "category": "characters_low",
                            "template_path": "a.png",
                        }
                    ]
                    for _ in crops
                ]

        frame1 = np.full((540, 960, 3), 100, dtype=np.uint8)
        cv2.rectangle(frame1, (110, 310), (210, 410), (180, 140, 90), -1)
        frame2 = frame1.copy()
        # 构造亮度均值差恰好为 4.0 (旧阈值 5.5 会误命中旧缓存, 新阈值 2.5 必须失效重查)
        frame2[300:420, 100:220] = np.clip(frame1[300:420, 100:220].astype(np.int16) + 4, 0, 255).astype(np.uint8)
        lock = threading.RLock()
        owner = types.SimpleNamespace(
            metric_engine=_CountingDM(),
            arcface_classifier=None,
            ocr_engine=None,
            _get_cache_lock=lambda: lock,
        )
        season = types.SimpleNamespace(
            characters={"三月七": {}, "刻律德菈": {}},
            resolve_character_name=lambda s: s,
            resolve_equipment_name=lambda s: s,
        )
        d1 = [{"class_name": "slot_bench", "box": [100, 300, 220, 420], "center": (160, 360)}]
        d2 = [{"class_name": "slot_bench", "box": [100, 300, 220, 420], "center": (160, 360)}]
        SlotMetricMatcher.run_metric_stage(owner, frame1, d1, True, season)
        SlotMetricMatcher.run_metric_stage(owner, frame2, d2, True, season)
        assert len(calls) == 2, "MAD=4.0 >= 2.5 时不得命中旧网格缓存"

    def test_temporal_tracker_blocks_single_frame_flicker_via_cos_gap(self):
        from core.perception._recognizer.slot_temporal_tracker import SlotTemporalTracker

        tracker = SlotTemporalTracker()
        key = ("slot_front", 4, 5)
        tracker.observe(key, "知更鸟·晴歌", similarity=0.95, cos_gap=0.25, prob=0.98, backend="arcface_onnx", ts=1.0)
        # 即使 similarity=0.92 >= 0.88 且 prob=0.92 >= 0.90, 但 cos_gap=0.04 < 0.10 -> 绝不单帧切换!
        d_flicker = tracker.observe(
            key,
            "刻律德菈",
            similarity=0.92,
            margin=0.80,
            cos_gap=0.04,
            prob=0.92,
            backend="arcface_onnx",
            ts=2.0,
        )
        assert d_flicker["name"] == "知更鸟·晴歌"
        assert d_flicker["switched"] is False
        assert d_flicker["temporal_stabilized"] is True

        # 当 cos_gap=0.14 >= 0.10 且 prob=0.95 >= 0.90 时才允许强切
        d_strong = tracker.observe(
            key,
            "飞霄",
            similarity=0.94,
            margin=0.85,
            cos_gap=0.14,
            prob=0.95,
            backend="arcface_onnx",
            ts=3.0,
        )
        assert d_strong["name"] == "飞霄"
        assert d_strong["switched"] is True
        assert d_strong["reason"] == "switch_strong"


# =======================================================================
# 5. metric_engine 纯乘性重排 + CIELAB a/b + Sobel-HOG + recognizer warmup
# =======================================================================
class TestMetricEngineDescriptorsAndWarmup:
    def test_multiplicative_gating_no_additive_inflation_and_descriptors(self, tmp_path: Path):
        from deep_metric.metric_engine import AssetGallery, DeepMetricEngine
        from utils.image_io import imwrite_unicode

        eng = DeepMetricEngine.__new__(DeepMetricEngine)
        eng.fuse_color_score = True
        eng.color_score_weight = 0.25
        eng.gallery = AssetGallery(tmp_path / "gal", embedding_dim=16)

        # 构造两个亮度接近但轮廓截然不同的图标 (横条 vs 竖条/十字)
        img_h = np.full((64, 64, 3), 40, dtype=np.uint8)
        cv2.rectangle(img_h, (8, 26), (56, 38), (220, 180, 60), -1)
        img_v = np.full((64, 64, 3), 40, dtype=np.uint8)
        cv2.rectangle(img_v, (26, 8), (38, 56), (220, 180, 60), -1)
        p_h = tmp_path / "h.png"
        p_v = tmp_path / "v.png"
        assert imwrite_unicode(p_h, img_h) and imwrite_unicode(p_v, img_v)

        lab_h = eng.extract_lab_ab_histogram(img_h)
        hog_h = eng.extract_sobel_hog_descriptor(img_h)
        hog_v = eng.extract_sobel_hog_descriptor(img_v)
        assert lab_h.shape == (144,)
        assert hog_h.shape == (512,)
        assert float(np.dot(hog_h, hog_h)) == pytest.approx(1.0, abs=1e-4)
        assert float(np.dot(hog_h, hog_v)) < 0.75, "Sobel-HOG 必须能区分同色不同轮廓图标"

        # 验证低原始分 (raw_sim=0.25) 经颜色与结构门禁后绝不会被加性抬升至 >= 0.30
        q_hist = eng.extract_color_histogram(img_h)
        q_sp = eng.extract_spatial_color_histogram(img_h)
        q_st = eng.extract_core_structure_vector(img_h)
        fused_c, _ = eng._fuse_color_score(q_hist, str(p_h), 0.25, q_spatial=q_sp, q_lab_hist=lab_h)
        fused_s, _ = eng._fuse_structure_score(q_st, str(p_h), fused_c, q_hog=hog_h)
        assert fused_c <= 0.25 * 1.05
        assert fused_s <= 0.25 * 1.10, f"纯乘性重排严禁加性抬升低原始分, got {fused_s}"

    def test_recognizer_warmup_runs_twice(self, monkeypatch):
        from core.perception.recognizer import LiveGameRecognizer

        calls = {"yolo": 0, "arc": 0, "emp": 0, "me": 0}

        def fake_init_model(self):
            self.yolo_model = types.SimpleNamespace(
                detect_boxes=lambda *a, **k: calls.__setitem__("yolo", calls["yolo"] + 1) or iter(())
            )

        def fake_init_metric(self):
            self.arcface_classifier = types.SimpleNamespace(
                size=192,
                empty_size=64,
                empty_sess=object(),
                _run_sess=lambda x: calls.__setitem__("arc", calls["arc"] + 1),
                predict_empty_probs=lambda x: calls.__setitem__("emp", calls["emp"] + 1),
            )
            self.metric_engine = types.SimpleNamespace(
                input_size=(224, 224),
                _forward_batch=lambda x: calls.__setitem__("me", calls["me"] + 1),
            )

        monkeypatch.setattr(LiveGameRecognizer, "_init_model", fake_init_model)
        monkeypatch.setattr(LiveGameRecognizer, "_init_metric_engine", fake_init_metric)
        monkeypatch.setattr(LiveGameRecognizer, "_init_ocr_engine", lambda self: None)
        monkeypatch.setattr(LiveGameRecognizer, "_init_capture", lambda self: None)

        rec = LiveGameRecognizer(warmup=True, enable_ocr=False)
        assert rec._warmed_up is True
        assert calls == {"yolo": 2, "arc": 2, "emp": 2, "me": 2}


# =======================================================================
# 6. Open-Set 校准拟合 + 候选导出绝不污染生产模型
# =======================================================================
class TestOpenSetCalibrationAndSafeExport:
    def test_fit_openset_calibration_ece_auroc_and_atomic_write(self, tmp_path: Path):
        from fit_openset_calibration import (
            atomic_write_calibration,
            build_feature_matrix,
            fit_logistic_calibration,
        )

        rng = np.random.default_rng(77)
        # 闭集正样本 (高 cos1, 高 cos_gap, 高 p1)
        c1_in = rng.uniform(0.56, 0.78, 80)
        cg_in = rng.uniform(0.18, 0.50, 80)
        p1_in = rng.uniform(0.95, 0.999, 80)
        # OOD 负样本 (低 cos1, 低 cos_gap, 中低 p1)
        c1_ood = rng.uniform(0.18, 0.42, 80)
        cg_ood = rng.uniform(0.01, 0.09, 80)
        p1_ood = rng.uniform(0.35, 0.85, 80)

        X = build_feature_matrix(
            np.concatenate([c1_in, c1_ood]),
            np.concatenate([cg_in, cg_ood]),
            np.concatenate([p1_in, p1_ood]),
        )
        y = np.concatenate([np.ones(80), np.zeros(80)])
        calib = fit_logistic_calibration(X, y)
        assert calib["metrics"]["auroc"] >= 0.98
        assert calib["metrics"]["ece"] <= 0.10
        assert calib["a"] > 0
        out_p = atomic_write_calibration(calib, tmp_path / "arcface_calibration.json")
        assert out_p.is_file()
        loaded = json.loads(out_p.read_text(encoding="utf-8"))
        assert loaded["a"] == pytest.approx(calib["a"])

    def test_train_script_candidate_export_never_touches_production_models(self, tmp_path: Path):
        from arcface_taxonomy import MODELS_DIR, build_taxonomy
        from train_arcface_classifier import main as train_main

        prod_onnx = MODELS_DIR / "arcface_slot_classifier.onnx"
        prod_meta = MODELS_DIR / "arcface_slot_classifier_meta.json"
        prod_idx = MODELS_DIR / "class_index.json"
        before_onnx_mtime = prod_onnx.stat().st_mtime_ns if prod_onnx.is_file() else None
        before_meta_mtime = prod_meta.stat().st_mtime_ns if prod_meta.is_file() else None
        before_idx_mtime = prod_idx.stat().st_mtime_ns if prod_idx.is_file() else None

        cand_dir = tmp_path / "arcface_v2_candidate_smoke"
        # 1-step 构图 + 导出冒烟 (使用 mobilenet_v3_small & --no-pretrained 保持毫秒级快速运行)
        rc = train_main([
            "--backbone", "mobilenet_v3_small",
            "--size", "64",
            "--embed-dim", "64",
            "--sub-centers", "3",
            "--adaface",
            "--steps", "1",
            "--batch", "4",
            "--workers", "0",
            "--val-every", "10",
            "--val-stress-n", "1",
            "--no-pretrained",
            "--train-empty-head",
            "--empty-steps", "2",
            "--empty-batch", "4",
            "--proto-k", "2",
            "--proto-samples", "2",
            "--no-prototypes",
            "--tag", "smoke_p02",
            "--run-dir", str(tmp_path / "run_smoke"),
            "--out-dir", str(cand_dir),
        ])
        assert rc == 0
        assert (cand_dir / "arcface_slot_classifier.onnx").is_file()
        assert (cand_dir / "arcface_slot_classifier_meta.json").is_file()
        assert (cand_dir / "class_index.json").is_file()
        assert (cand_dir / "empty_slot_head.onnx").is_file()
        assert (cand_dir / "empty_slot_head_meta.json").is_file()

        cand_meta = json.loads((cand_dir / "arcface_slot_classifier_meta.json").read_text(encoding="utf-8"))
        assert cand_meta["schema_version"] == "2.0"
        assert cand_meta["arcface"]["sub_centers"] == 3
        assert cand_meta["arcface"]["adaface"] is True
        assert cand_meta["empty_index"] is None
        assert "jjwzx" in cand_meta["class_names"]
        assert len(cand_meta["category_slices"]["specials"]) >= 2

        # 严禁污染生产目录
        if before_onnx_mtime is not None:
            assert prod_onnx.stat().st_mtime_ns == before_onnx_mtime
        if before_meta_mtime is not None:
            assert prod_meta.stat().st_mtime_ns == before_meta_mtime
        if before_idx_mtime is not None:
            assert prod_idx.stat().st_mtime_ns == before_idx_mtime
