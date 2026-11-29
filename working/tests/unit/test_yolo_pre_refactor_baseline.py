# -*- coding: utf-8 -*-
"""
tests/unit/test_yolo_pre_refactor_baseline.py - A:\YOLO 重构前基线逻辑与性能契约验证套件

覆盖范围 (无 GPU / 无重型在线权重依赖):
1. utils.image_io: imread_unicode, imwrite_unicode (ASCII & 中文/Unicode 路径, 空/缺失保护)
2. tools.season_harvester: _match_candidate_name, SeasonHarvester.validate 余弦冲突矩阵逻辑
3. training.train_weighted: CustomWeightedDetectionLoss (E[w]=1.0 归一化, 惩罚倍率, focal_gamma, small_target_boost, 梯度回传)
4. rapid_ocr.ocr_engine: compute_phash_fingerprint, clean_numeric_confusion, _clean_numeric_tokens,
   RapidOCREngine (recognize_roi + skip_detection + LRU 缓存, extract_gold, extract_numbers, recognize_rois_bypass_batch)
5. deep_metric.metric_engine: DeepMetricEngine (preprocess, extract_color_histogram, _fuse_color_score,
   query_batch, query, recognize_crop), FaissHNSWIndexer, AdaptiveClusterColdStart, AssetGallery, get_canonical_label
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
import types
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

# 确保 A:\YOLO 与 A:\working 均在 sys.path 中
_WORKING_ROOT = Path(__file__).resolve().parents[2]
_YOLO_ROOT = _WORKING_ROOT.parent / "YOLO"
for _p in (str(_YOLO_ROOT), str(_WORKING_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_yolo_season_harvester():
    """显式加载 A:\\YOLO\\tools\\season_harvester.py（避免与 A:\\working\\tools 包名冲突）"""
    harvester_path = _YOLO_ROOT / "tools" / "season_harvester.py"
    spec = importlib.util.spec_from_file_location("yolo_tools_season_harvester", harvester_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_yolo_harvester_mod = _load_yolo_season_harvester()
SeasonHarvester = _yolo_harvester_mod.SeasonHarvester
_match_candidate_name = _yolo_harvester_mod._match_candidate_name

from utils.image_io import imread_unicode, imwrite_unicode
from training.train_weighted import CustomWeightedDetectionLoss
from rapid_ocr.ocr_engine import (
    RapidOCREngine,
    _clean_numeric_tokens,
    clean_numeric_confusion,
    compute_phash_fingerprint,
)
import rapid_ocr.ocr_engine as ocr_module
from deep_metric.metric_engine import (
    AdaptiveClusterColdStart,
    AssetGallery,
    DeepMetricEngine,
    FaissHNSWIndexer,
    get_canonical_label,
)


# =====================================================================
# 1. utils.image_io 基线测试
# =====================================================================
class TestImageIOBaseline:
    def test_ascii_and_unicode_roundtrip(self, tmp_path: Path):
        img = np.zeros((32, 48, 3), dtype=np.uint8)
        img[:, :24] = (10, 120, 230)
        img[8:24, 24:] = (200, 50, 90)

        ascii_path = tmp_path / "ascii_sample.png"
        assert imwrite_unicode(str(ascii_path), img) is True
        loaded_ascii = imread_unicode(str(ascii_path))
        assert loaded_ascii is not None
        assert np.array_equal(loaded_ascii, img)

        unicode_path = tmp_path / "中文子目录_测试" / "角色_砂金_①.png"
        assert imwrite_unicode(unicode_path, img) is True
        assert unicode_path.exists()
        loaded_unicode = imread_unicode(unicode_path)
        assert loaded_unicode is not None
        assert np.array_equal(loaded_unicode, img)

    def test_ext_override_and_grayscale_flag(self, tmp_path: Path):
        img = np.full((24, 24, 3), 180, dtype=np.uint8)
        no_ext_path = tmp_path / "中文无后缀图像"
        assert imwrite_unicode(no_ext_path, img, ext="png") is True
        gray = imread_unicode(no_ext_path, flags=cv2.IMREAD_GRAYSCALE)
        assert gray is not None
        assert gray.ndim == 2
        assert gray.shape == (24, 24)

    def test_empty_missing_and_corrupt_guards(self, tmp_path: Path):
        # 读取不存在文件
        assert imread_unicode(tmp_path / "不存在的图片.png") is None

        # 读取 0 字节文件
        empty_file = tmp_path / "empty_零字节.png"
        empty_file.write_bytes(b"")
        assert imread_unicode(empty_file) is None

        # 读取损坏字节文件
        corrupt_file = tmp_path / "corrupt.png"
        corrupt_file.write_bytes(b"not_a_valid_image_payload")
        assert imread_unicode(corrupt_file) is None

        # 写入 None 或空矩阵
        assert imwrite_unicode(tmp_path / "out_none.png", None) is False  # type: ignore[arg-type]
        assert imwrite_unicode(tmp_path / "out_empty.png", np.empty((0, 0, 3), dtype=np.uint8)) is False


# =====================================================================
# 2. tools.season_harvester 基线测试
# =====================================================================
class TestSeasonHarvesterBaseline:
    def test_match_candidate_name(self):
        candidates = {"砂金", "刃", "姬子·启行", "千冶·刃", "流萤"}
        assert _match_candidate_name("", candidates) is None
        assert _match_candidate_name("砂金", set()) is None
        # 精确单字匹配允许命中
        assert _match_candidate_name("刃", candidates) == "刃"
        # 非精确单字拒绝误匹配
        assert _match_candidate_name("姬", candidates) is None
        # 子串对齐优先匹配最长候选名
        assert _match_candidate_name("商店姬子·启行卡片", candidates) == "姬子·启行"
        assert _match_candidate_name("流萤(2星)", candidates) == "流萤"
        assert _match_candidate_name("未知英雄", candidates) is None

    def test_validate_cosine_conflict_matrix(self, tmp_path: Path, caplog):
        season_dir = tmp_path / "season_test"
        gallery_chars = season_dir / "gallery" / "characters"
        gallery_chars.mkdir(parents=True, exist_ok=True)
        # 需存在至少一个文件以激活 active_gallery 探测
        (gallery_chars / "dummy.png").write_bytes(b"0")

        harvester = SeasonHarvester(season_dir=season_dir)
        # 构建最小合规 manifest
        char_a = types.SimpleNamespace(multi_bonds=["守护"], independent_bond=None)
        char_b = types.SimpleNamespace(multi_bonds=["守护"], independent_bond=None)
        manifest = types.SimpleNamespace(
            characters={"砂金": char_a, "符玄": char_b},
            bonds={"守护": {}},
            equipment={"轮滑鞋": {}, "折叠小刀": {}, "反重力皮靴": {}},
        )
        harvester.season_mgr = types.SimpleNamespace(
            manifest=manifest,
            _recipe_lookup={("轮滑鞋", "折叠小刀"): "反重力皮靴"},
        )

        # 构造单位归一化特征矩阵:
        # 0 & 1 同类别('characters')不同角色且余弦相似度 ≈ 0.96 > 0.92 -> 触发冲突告警
        # 2 同类别不同角色且正交 (sim=0.0) -> 无告警
        # 3 不同类别('items')与 0 完全相同 (sim=1.0) -> 跨类别不告警
        v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v1 = np.array([0.96, np.sqrt(1.0 - 0.96**2), 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        v3 = v0.copy()

        fake_gallery = types.SimpleNamespace(
            features=np.stack([v0, v1, v2, v3], axis=0),
            canonical_labels=["砂金", "符玄", "流萤", "轮滑鞋"],
            categories=["characters", "characters", "characters", "items"],
        )
        fake_metric = types.SimpleNamespace(gallery=fake_gallery)

        with mock.patch("deep_metric.metric_engine.DeepMetricEngine", return_value=fake_metric):
            with caplog.at_level("WARNING"):
                ok = harvester.validate()

        assert ok is True
        conflict_logs = [r.message for r in caplog.records if "特征余弦冲突告警" in r.message]
        assert len(conflict_logs) == 1
        assert "砂金" in conflict_logs[0] and "符玄" in conflict_logs[0]

    def test_validate_returns_false_on_missing_manifest_or_empty_tables(self, tmp_path: Path):
        harvester = SeasonHarvester(season_dir=tmp_path / "empty_season")
        harvester.season_mgr = None
        assert harvester.validate() is False

        harvester.season_mgr = types.SimpleNamespace(
            manifest=types.SimpleNamespace(characters={}, bonds={}, equipment={}),
            _recipe_lookup={},
        )
        # 避免回退到真实 A:\YOLO\deep_metric\gallery 触发在线/本地重型模型加载
        with mock.patch("deep_metric.metric_engine.DeepMetricEngine", side_effect=RuntimeError("mocked_skip")):
            assert harvester.validate() is False


# =====================================================================
# 3. training.train_weighted 基线测试
# =====================================================================
class _DummyDetectionModel(nn.Module):
    def __init__(self, nc: int = 10, reg_max: int = 16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        detect_head = types.SimpleNamespace(
            stride=self.stride,
            nc=nc,
            reg_max=reg_max,
        )
        self.model = [None, detect_head]
        self.args = types.SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.dummy_param = nn.Parameter(torch.zeros(1))


def _make_synthetic_preds_and_batch(
    nc: int = 10,
    reg_max: int = 16,
    box_wh: tuple[float, float] = (0.05, 0.05),
    cls_id: int = 0,
    score_logit: float = 0.0,
    empty_targets: bool = False,
):
    # 输入 64x64，stride=[8, 16, 32] -> 特征图 8x8, 4x4, 2x2 -> 总锚点数 64+16+4=84
    feats = [
        torch.zeros(1, 16, 8, 8),
        torch.zeros(1, 16, 4, 4),
        torch.zeros(1, 16, 2, 2),
    ]
    n_anchors = 84
    boxes = torch.zeros(1, reg_max * 4, n_anchors, dtype=torch.float32, requires_grad=True)
    scores = torch.full((1, nc, n_anchors), score_logit, dtype=torch.float32, requires_grad=True)
    preds = {"feats": feats, "boxes": boxes, "scores": scores}

    if empty_targets:
        batch = {
            "batch_idx": torch.zeros((0,), dtype=torch.float32),
            "cls": torch.zeros((0, 1), dtype=torch.float32),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32),
        }
    else:
        batch = {
            "batch_idx": torch.tensor([0.0], dtype=torch.float32),
            "cls": torch.tensor([[float(cls_id)]], dtype=torch.float32),
            "bboxes": torch.tensor([[0.5, 0.5, box_wh[0], box_wh[1]]], dtype=torch.float32),
        }
    return preds, batch


class TestCustomWeightedDetectionLossBaseline:
    def test_class_weights_normalization_and_multipliers(self):
        model = _DummyDetectionModel(nc=10)
        penalties = {0: 3.0, 7: 1.5, 8: 2.0, 99: 10.0}  # 99 超出 nc，应被安全忽略
        criterion = CustomWeightedDetectionLoss(
            model=model,
            penalty_multipliers=penalties,
            small_target_boost=1.3,
            focal_gamma=1.5,
        )
        w = criterion.class_weights.squeeze()
        assert w.shape == (10,)
        assert abs(float(w.mean().item()) - 1.0) < 1e-5
        # 未配置类别默认倍率 1.0，校验相对比值严格保留
        base = float(w[1].item())
        assert abs(float(w[0].item()) / base - 3.0) < 1e-5
        assert abs(float(w[7].item()) / base - 1.5) < 1e-5
        assert abs(float(w[8].item()) / base - 2.0) < 1e-5

    def test_focal_gamma_modulates_cls_loss(self):
        model = _DummyDetectionModel(nc=10)
        crit_no_focal = CustomWeightedDetectionLoss(model=model, focal_gamma=0.0)
        crit_focal = CustomWeightedDetectionLoss(model=model, focal_gamma=2.0)

        preds1, batch1 = _make_synthetic_preds_and_batch(score_logit=2.0)
        preds2, batch2 = _make_synthetic_preds_and_batch(score_logit=2.0)

        _, loss1, _ = crit_no_focal.get_assigned_targets_and_loss(preds1, batch1)
        _, loss2, _ = crit_focal.get_assigned_targets_and_loss(preds2, batch2)
        # |target - sigmoid(logit)|^gamma < 1，因此开启 focal_gamma 会显著压低易样本分类损失
        assert float(loss2[1].item()) < float(loss1[1].item())

    def test_small_target_boost_only_affects_small_boxes(self):
        model = _DummyDetectionModel(nc=10)
        crit_base = CustomWeightedDetectionLoss(model=model, small_target_boost=1.0)
        crit_boost = CustomWeightedDetectionLoss(model=model, small_target_boost=2.5)

        # 小目标: 0.035 * 0.035 = 0.001225 < (48/1280)^2 = 0.00140625 (等效 48x48 @ 1280 阈值)
        # 将中心置于 stride=8 锚点 (3.5/8=0.4375) 以确保小框覆盖至少一个锚点
        p1, b1 = _make_synthetic_preds_and_batch(box_wh=(0.035, 0.035))
        p2, b2 = _make_synthetic_preds_and_batch(box_wh=(0.035, 0.035))
        b1["bboxes"][0, 0] = 0.4375
        b1["bboxes"][0, 1] = 0.4375
        b2["bboxes"][0, 0] = 0.4375
        b2["bboxes"][0, 1] = 0.4375
        _, loss_small_base, _ = crit_base.get_assigned_targets_and_loss(p1, b1)
        _, loss_small_boost, _ = crit_boost.get_assigned_targets_and_loss(p2, b2)
        assert float(loss_small_boost[0].item()) > float(loss_small_base[0].item())

        # 大目标: 0.5 * 0.5 = 0.25 >= 0.03 -> small_target_boost 不应产生变化
        p3, b3 = _make_synthetic_preds_and_batch(box_wh=(0.50, 0.50))
        p4, b4 = _make_synthetic_preds_and_batch(box_wh=(0.50, 0.50))
        _, loss_big_base, _ = crit_base.get_assigned_targets_and_loss(p3, b3)
        _, loss_big_boost, _ = crit_boost.get_assigned_targets_and_loss(p4, b4)
        assert abs(float(loss_big_boost[0].item()) - float(loss_big_base[0].item())) < 1e-6

    def test_gradient_flow_non_empty_and_empty_batch(self):
        model = _DummyDetectionModel(nc=10)
        criterion = CustomWeightedDetectionLoss(model=model)

        preds, batch = _make_synthetic_preds_and_batch(box_wh=(0.08, 0.08))
        _, loss, loss_dict = criterion.get_assigned_targets_and_loss(preds, batch)
        assert set(loss_dict.keys()) == {"box_loss", "cls_loss", "dfl_loss"}
        total = loss.sum()
        total.backward()
        assert preds["boxes"].grad is not None and torch.isfinite(preds["boxes"].grad).all()
        assert preds["scores"].grad is not None and torch.isfinite(preds["scores"].grad).all()
        assert float(preds["boxes"].grad.abs().sum().item()) > 0.0
        assert float(preds["scores"].grad.abs().sum().item()) > 0.0

        # 空目标批次也应安全反向传播且不崩溃
        preds_empty, batch_empty = _make_synthetic_preds_and_batch(empty_targets=True)
        _, loss_empty, _ = criterion.get_assigned_targets_and_loss(preds_empty, batch_empty)
        loss_empty.sum().backward()
        assert preds_empty["scores"].grad is not None


# =====================================================================
# 4. rapid_ocr.ocr_engine 基线测试
# =====================================================================
class TestRapidOCREngineBaseline:
    def _build_mocked_engine(self, mock_ocr_callable, **kwargs) -> RapidOCREngine:
        with mock.patch.object(ocr_module, "RapidOCR", return_value=mock_ocr_callable):
            return RapidOCREngine(device="cpu", use_cuda=False, **kwargs)

    def test_phash_and_numeric_confusion_helpers(self):
        assert compute_phash_fingerprint(None) == ""  # type: ignore[arg-type]
        assert compute_phash_fingerprint(np.empty((0, 0, 3), dtype=np.uint8)) == ""

        img_a = np.full((32, 64, 3), 220, dtype=np.uint8)
        img_a[:, 32:] = 40
        img_b = np.full((32, 64, 3), 40, dtype=np.uint8)
        img_b[:, 32:] = 220
        fp_a1 = compute_phash_fingerprint(img_a)
        fp_a2 = compute_phash_fingerprint(img_a.copy())
        fp_b = compute_phash_fingerprint(img_b)
        assert len(fp_a1) == 16
        assert fp_a1 == fp_a2
        assert fp_a1 != fp_b

        assert clean_numeric_confusion("") == ""
        assert clean_numeric_confusion("OoIl|!SsB") == "001111558"
        assert _clean_numeric_tokens("") == ""
        # 仅清洗由 [0-9OoIl|!SsB] 构成的纯数值/混淆词元，保留包含非混淆字母的普通英文词
        assert _clean_numeric_tokens("Gold: O50 Shop S8 Level 1l") == "Gold: 050 Shop 58 Level 11"

    def test_recognize_roi_skip_detection_fallback_and_lru_cache(self):
        calls = []

        def fake_ocr(img, **kwargs):
            calls.append(kwargs)
            if kwargs.get("use_det") is False:
                if getattr(fake_ocr, "raise_bypass", False):
                    raise RuntimeError("bypass unsupported")
                return [("1234", 0.96), ("low_conf", 0.10)], [1.0]
            return [([[0, 0], [40, 0], [40, 20], [0, 20]], "fallback_ok", 0.91)], [2.0]

        engine = self._build_mocked_engine(fake_ocr, max_cache_entries=2, text_score_thresh=0.5)
        canvas = np.full((100, 120, 3), 180, dtype=np.uint8)
        canvas[10:50, 10:60] = 20

        # 1. skip_detection=True 命中 Rec-only 旁路且过滤低置信条目
        text1, score1 = engine.recognize_roi(canvas, box=[10, 10, 60, 50], skip_detection=True, use_cache=True)
        assert text1 == "1234"
        assert score1 == 0.96
        assert calls[-1] == {"use_det": False, "use_cls": False}

        # 2. 相同切片再次识别应直接命中 LRU 缓存，不新增 OCR 调用
        prev_count = len(calls)
        text2, score2 = engine.recognize_roi(canvas, box=[10, 10, 60, 50], skip_detection=True, use_cache=True)
        assert (text2, score2) == ("1234", 0.96)
        assert len(calls) == prev_count

        # 3. 越界 box 返回空结果且不调用 OCR
        assert engine.recognize_roi(canvas, box=[200, 200, 250, 250]) == ("", 0.0)
        assert len(calls) == prev_count

        # 4. 旁路抛出异常时安全回退至完整检测
        fake_ocr.raise_bypass = True  # type: ignore[attr-defined]
        text3, score3 = engine.recognize_roi(canvas, box=[10, 10, 60, 50], skip_detection=True, use_cache=False)
        assert text3 == "fallback_ok"
        assert score3 == 0.91

        # 5. LRU 容量淘汰验证 (max_cache_entries=2)
        fake_ocr.raise_bypass = False  # type: ignore[attr-defined]
        img1 = np.zeros((40, 40, 3), dtype=np.uint8)
        img1[:, 20:] = 255
        img2 = np.zeros((40, 40, 3), dtype=np.uint8)
        img2[20:, :] = 255
        img3 = np.zeros((40, 40, 3), dtype=np.uint8)
        img3[:20, :20] = 255
        engine.recognize_roi(img1, skip_detection=True, use_cache=True)
        engine.recognize_roi(img2, skip_detection=True, use_cache=True)
        engine.recognize_roi(img3, skip_detection=True, use_cache=True)
        assert len(engine._fingerprint_cache) <= 2

    def test_extract_gold_numbers_and_bypass_batch(self):
        mock_ocr = mock.MagicMock()
        engine = self._build_mocked_engine(mock_ocr, text_score_thresh=0.5)
        img = np.full((80, 200, 3), 240, dtype=np.uint8)

        # 1. extract_gold 旁路模式（含字符纠偏与 G 等级前缀过滤，无 <=999 人工上限）
        mock_ocr.return_value = ([("G10 O125O", 0.95)], [1.0])
        assert engine.extract_gold(img, box=[0, 0, 100, 40], fast_bypass=True) == 1250

        # 2. extract_gold 旁路检测到中文时自动回退至空间位置过滤 (rel_y ≈ 0.45 优先)
        def gold_fallback_side_effect(roi, **kwargs):
            if kwargs.get("use_det") is False:
                return [("商店 99", 0.92)], [1.0]
            h = roi.shape[0]
            # 构造两个数字候选：一个位于 y=0.10*h (商店噪声)，一个位于 y=0.45*h (真实金币)
            return [
                ([[5, int(h * 0.05)], [50, int(h * 0.05)], [50, int(h * 0.15)], [5, int(h * 0.15)]], "999", 0.99),
                ([[5, int(h * 0.40)], [50, int(h * 0.40)], [50, int(h * 0.50)], [5, int(h * 0.50)]], "76", 0.90),
            ], [1.0]

        mock_ocr.side_effect = gold_fallback_side_effect
        # 构造非纯色切片以避免与上方纯色图产生相同全零 pHash 指纹而命中 LRU 缓存
        img2 = np.full((80, 200, 3), 120, dtype=np.uint8)
        img2[10:40, 10:80] = 230
        assert engine.extract_gold(img2, box=[10, 10, 150, 70], fast_bypass=True) == 76

        # 3. extract_numbers 带 box 与不带 box（使用独立图案避免命中前面纯色图 LRU 缓存）
        img3 = np.full((80, 200, 3), 240, dtype=np.uint8)
        img3[:20, :30] = 30
        mock_ocr.side_effect = None
        mock_ocr.return_value = ([("Pop S/8", 0.93)], [1.0])
        assert engine.extract_numbers(img3, box=[0, 0, 80, 40], fast_bypass=True) == 5

        mock_ocr.return_value = ([([[0, 0], [50, 0], [50, 20], [0, 20]], "Round 12", 0.95)], [1.0])
        assert engine.extract_numbers(img3, box=None) == 12

        # 4. recognize_rois_bypass_batch 批量旁路顺序与结果校验
        results_iter = iter([
            ([("50", 0.99)], [0.5]),
            ([("4/7", 0.94)], [0.5]),
        ])
        mock_ocr.side_effect = lambda roi, **kw: next(results_iter)
        b1_img = np.zeros((80, 200, 3), dtype=np.uint8)
        b1_img[0:40, 0:40] = 255
        b1_img[40:80, 100:180] = 128
        batch_out = engine.recognize_rois_bypass_batch(b1_img, boxes=[[0, 0, 80, 40], [100, 40, 180, 80]], use_cache=False)
        assert batch_out == [("50", 0.99), ("4/7", 0.94)]


# =====================================================================
# 5. deep_metric.metric_engine 基线测试
# =====================================================================
class TestDeepMetricEngineBaseline:
    def _make_mocked_onnx_engine(
        self,
        tmp_path: Path,
        embed_fn=None,
        backbone_type: str = "dinov2",
        **kwargs,
    ) -> DeepMetricEngine:
        dim = 384 if backbone_type == "dinov2" else 576
        dummy_onnx = tmp_path / ("dummy_dinov2.onnx" if backbone_type == "dinov2" else "dummy_mobilenet.onnx")
        dummy_onnx.write_bytes(b"mock_onnx")

        if embed_fn is None:
            def embed_fn(batch_arr: np.ndarray) -> np.ndarray:
                out = np.zeros((batch_arr.shape[0], dim), dtype=np.float32)
                # 将均值通道编码进前 3 维，保证可分离特征响应
                means = batch_arr.mean(axis=(2, 3))
                out[:, :3] = means
                out[:, 3] = 1.0
                return out

        mock_session = mock.MagicMock()
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]
        mock_session.get_inputs.return_value = [
            types.SimpleNamespace(name="input"),
            types.SimpleNamespace(name="masks"),
        ]

        def run_side_effect(_outputs, feed):
            arr = feed["input"]
            assert "masks" in feed and feed["masks"].shape == (arr.shape[0], 1)
            return [embed_fn(arr)]

        mock_session.run.side_effect = run_side_effect

        with mock.patch("onnxruntime.InferenceSession", return_value=mock_session):
            return DeepMetricEngine(
                model_path=str(dummy_onnx),
                gallery_dir=str(kwargs.pop("gallery_dir", tmp_path / "empty_gallery")),
                device="cpu",
                backbone_type=backbone_type,
                **kwargs,
            )

    def test_get_canonical_label(self):
        assert get_canonical_label("") == ""
        assert get_canonical_label("syq_v2") == "syq"
        assert get_canonical_label("agly_1") == "agly"
        assert get_canonical_label("砂金_v12") == "砂金"
        assert get_canonical_label("agly") == "agly"

    def test_faiss_hnsw_indexer_and_fallback(self):
        rng = np.random.default_rng(123)
        vecs = rng.standard_normal((16, 32)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        indexer = FaissHNSWIndexer(dimension=32, m_links=16, ef_search=32)
        indexer.add(vecs)
        sims, idxs = indexer.search(vecs[3], top_k=3)
        assert sims.shape == (1, 3)
        assert idxs[0, 0] == 3
        assert abs(float(sims[0, 0]) - 1.0) < 1e-4

        # 强制验证纯 NumPy BLAS 回退检索路径
        indexer.is_faiss = False
        indexer.index = None
        sims_np, idxs_np = indexer.search(vecs[:2], top_k=2)
        assert list(idxs_np[:, 0]) == [0, 1]
        assert np.allclose(sims_np[:, 0], 1.0, atol=1e-4)

        indexer.reset()
        empty_sims, empty_idxs = indexer.search(vecs[:1], top_k=2)
        assert empty_sims.size == 0 and empty_idxs.size == 0

    def test_adaptive_cluster_cold_start_observe(self):
        clusterer = AdaptiveClusterColdStart(cluster_sim_threshold=0.85, min_cluster_samples=3)
        assert clusterer.observe(None) is None  # type: ignore[arg-type]
        assert clusterer.observe(np.array([], dtype=np.float32)) is None

        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        assert clusterer.observe(v1) is None
        assert clusterer.observe(v1) is None
        lbl = clusterer.observe(v1)
        assert lbl == "provisional_cluster_001"
        # 正交特征独立开创新簇
        assert clusterer.observe(v2) is None
        assert len(clusterer.clusters) == 2
        assert len(clusterer.get_provisional_candidates()) == 1

    def test_asset_gallery_cache_validity_save_load(self, tmp_path: Path):
        gallery_dir = tmp_path / "gallery"
        chars_dir = gallery_dir / "characters"
        items_dir = gallery_dir / "items"
        chars_dir.mkdir(parents=True)
        items_dir.mkdir(parents=True)

        img_a = np.full((32, 32, 3), 200, dtype=np.uint8)
        img_b = np.full((32, 32, 3), 80, dtype=np.uint8)
        p_a = chars_dir / "砂金_v2.png"
        p_b = items_dir / "日冕.png"
        assert imwrite_unicode(p_a, img_a)
        assert imwrite_unicode(p_b, img_b)
        # 混入非图像文件不应导致缓存失效
        (chars_dir / "readme.txt").write_text("ignore", encoding="utf-8")

        gal = AssetGallery(gallery_dir, embedding_dim=64, cache_prefix="test")
        assert gal.is_cache_valid() is False
        gal.features = np.eye(2, 64, dtype=np.float32)
        gal.labels = ["砂金_v2", "日冕"]
        gal.canonical_labels = ["砂金", "日冕"]
        gal.categories = ["characters", "items"]
        gal.file_paths = [str(p_a.resolve()), str(p_b.resolve())]
        gal.mtimes = {
            str(p_a.resolve()): p_a.stat().st_mtime,
            str(p_b.resolve()): p_b.stat().st_mtime,
        }
        gal.save_cache()
        assert gal.is_cache_valid() is True

        gal2 = AssetGallery(gallery_dir, embedding_dim=64, cache_prefix="test")
        assert gal2.is_cache_valid() is True
        assert gal2.load_cache() is True
        assert gal2.labels == ["砂金_v2", "日冕"]
        assert gal2.canonical_labels == ["砂金", "日冕"]
        assert len(gal2.color_hists) == 2

        # 维度不匹配应拒绝加载
        gal_bad_dim = AssetGallery(gallery_dir, embedding_dim=128, cache_prefix="test")
        assert gal_bad_dim.load_cache() is False

        # 新增图像文件后缓存失效
        imwrite_unicode(chars_dir / "流萤.png", img_a)
        assert gal2.is_cache_valid() is False

    def test_preprocess_histogram_and_fuse_color_score(self, tmp_path: Path):
        engine = self._make_mocked_onnx_engine(tmp_path)

        gray = np.full((64, 64), 128, dtype=np.uint8)
        bgra = np.full((64, 64, 4), 128, dtype=np.uint8)
        for sample in (gray, bgra):
            out = engine.preprocess(sample)
            assert out.shape == (1, 3, 224, 224)
            assert out.dtype == np.float32

        # 空图像与纯红/纯蓝图像直方图测试
        assert np.all(engine.extract_color_histogram(np.empty((0, 0, 3), dtype=np.uint8)) == 0.0)
        red_img = np.zeros((48, 48, 3), dtype=np.uint8)
        red_img[:, :] = (0, 0, 220)
        blue_img = np.zeros((48, 48, 3), dtype=np.uint8)
        blue_img[:, :] = (220, 0, 0)
        h_red = engine.extract_color_histogram(red_img)
        h_blue = engine.extract_color_histogram(blue_img)
        assert h_red.shape == (18, 8)
        assert abs(float(h_red.sum()) - 1.0) < 1e-4

        red_path = tmp_path / "red.png"
        blue_path = tmp_path / "blue.png"
        imwrite_unicode(red_path, red_img)
        imwrite_unicode(blue_path, blue_img)

        fused_same, c_same = engine._fuse_color_score(h_red, str(red_path), 0.80)
        fused_diff, c_diff = engine._fuse_color_score(h_red, str(blue_path), 0.80)
        assert c_same >= 0.99 and fused_same > 0.80
        assert c_diff < 0.25 and fused_diff < 0.80

        # 关闭颜色融合后直接返回 raw_sim
        engine.configure(fuse_color_score=False)
        assert engine._fuse_color_score(h_red, str(blue_path), 0.80) == (0.80, 1.0)

    def test_query_batch_query_and_recognize_crop(self, tmp_path: Path):
        gallery_dir = tmp_path / "gallery"
        (gallery_dir / "characters_high").mkdir(parents=True)
        (gallery_dir / "items").mkdir(parents=True)

        # 生成色彩与亮度截然不同的模板图像
        hero_a = np.full((64, 64, 3), (20, 30, 230), dtype=np.uint8)  # 偏红
        hero_b = np.full((64, 64, 3), (230, 30, 20), dtype=np.uint8)  # 偏蓝
        item_c = np.full((64, 64, 3), (20, 220, 40), dtype=np.uint8)  # 偏绿
        imwrite_unicode(gallery_dir / "characters_high" / "流萤_v2.png", hero_a)
        imwrite_unicode(gallery_dir / "characters_high" / "流萤_v3.png", hero_a)
        imwrite_unicode(gallery_dir / "characters_high" / "砂金.png", hero_b)
        imwrite_unicode(gallery_dir / "items" / "日冕.png", item_c)

        # 使用颜色通道加权特征以保证不同颜色图像完全可分
        def color_embed(batch_arr: np.ndarray) -> np.ndarray:
            feats = np.zeros((batch_arr.shape[0], 384), dtype=np.float32)
            feats[:, :3] = batch_arr.mean(axis=(2, 3))
            return feats

        engine = self._make_mocked_onnx_engine(
            tmp_path,
            embed_fn=color_embed,
            gallery_dir=gallery_dir,
            fuse_color_score=True,
        )
        assert len(engine.gallery.labels) == 4

        # 1. query_batch 多类别与 aggregate_canonical=True 聚合验证
        batch_res = engine.query_batch(
            [hero_a, item_c],
            categories=["characters", "items"],
            top_k=3,
            min_similarity=0.30,
        )
        assert len(batch_res) == 2
        assert batch_res[0][0]["canonical_name"] == "流萤"
        assert batch_res[0][0]["rank"] == 1
        # 同名多版本应聚合成 1 个流萤条目
        assert sum(1 for r in batch_res[0] if r["canonical_name"] == "流萤") == 1
        assert batch_res[1][0]["canonical_name"] == "日冕"

        # 2. query 单张接口
        single_res = engine.query(hero_b, category="characters", top_k=2, min_similarity=0.30)
        assert single_res[0]["canonical_name"] == "砂金"

        # 3. recognize_crop: center_roi_ratio + mask + label_resolver
        framed_crop = hero_b.copy()
        framed_crop[:8, :] = (0, 255, 255)  # 边缘加噪条
        mask = np.ones((64, 64), dtype=np.uint8) * 255
        engine.label_resolver = lambda raw_lbl, cat: f"resolved::{get_canonical_label(raw_lbl)}"
        rec = engine.recognize_crop(
            framed_crop,
            category_filter="characters",
            center_roi_ratio=(0.1, 0.15, 0.9, 0.9),
            mask=mask,
            min_similarity=0.30,
        )
        assert rec is not None
        assert rec["label"] == "砂金"
        assert rec["canonical_name"] == "resolved::砂金"
        assert engine.recognize_crop(np.empty((0, 0, 3), dtype=np.uint8)) is None

    def test_baseline_throughput_contract(self, tmp_path: Path):
        engine = self._make_mocked_onnx_engine(tmp_path)
        sample = np.random.randint(0, 255, (96, 96, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = engine.preprocess(sample)
            _ = engine.extract_color_histogram(sample)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # 20 次基础预处理 + 直方图应在极宽松阈值 (< 1000ms) 内完成，记录基线性能
        assert elapsed_ms < 1000.0


# =====================================================================
# 6. Phase 1 重构契约与快路径回归验证
# =====================================================================
class TestPhase1RefactoredContracts:
    def test_image_io_ascii_fast_path_and_ext_fallback(self, tmp_path: Path):
        img = np.full((16, 16, 3), 123, dtype=np.uint8)
        ascii_path = tmp_path / "fast_ascii.png"
        with mock.patch("cv2.imwrite", wraps=cv2.imwrite) as spy_imwrite, \
             mock.patch("cv2.imread", wraps=cv2.imread) as spy_imread:
            assert imwrite_unicode(ascii_path, img) is True
            assert spy_imwrite.call_count == 1
            loaded = imread_unicode(ascii_path)
            assert spy_imread.call_count == 1
            assert loaded is not None and np.array_equal(loaded, img)

        # ASCII 无后缀路径指定 ext="png" 应安全回退 imencode + tofile，不崩溃
        no_ext_ascii = tmp_path / "ascii_no_ext"
        assert imwrite_unicode(no_ext_ascii, img, ext="png") is True
        assert imread_unicode(no_ext_ascii) is not None

    def test_train_weighted_class_weights_alias_and_criterion_forwarding(self):
        from training.train_weighted import _init_weighted_criterion

        model = _DummyDetectionModel(nc=5)
        # dict 形式 class_weights 别名
        c_dict = CustomWeightedDetectionLoss(model=model, class_weights={0: 2.0, 4: 4.0})
        w_d = c_dict.class_weights.squeeze()
        assert abs(float(w_d.mean().item()) - 1.0) < 1e-5
        assert abs(float(w_d[4].item()) / float(w_d[1].item()) - 4.0) < 1e-5

        # list / tensor 形式 class_weights 别名
        c_seq = CustomWeightedDetectionLoss(model=model, class_weights=[2.0, 1.0, 1.0, 1.0, 5.0])
        w_s = c_seq.class_weights.squeeze()
        assert abs(float(w_s.mean().item()) - 1.0) < 1e-5
        assert abs(float(w_s[4].item()) / float(w_s[1].item()) - 5.0) < 1e-5

        # _init_weighted_criterion 透传 _small_target_boost / _focal_gamma
        model._penalty_multipliers = {0: 3.0}  # type: ignore[attr-defined]
        model._small_target_boost = 2.2  # type: ignore[attr-defined]
        model._focal_gamma = 2.5  # type: ignore[attr-defined]
        crit = _init_weighted_criterion(model)
        assert crit.small_target_boost == 2.2
        assert crit.focal_gamma == 2.5

        # 缓存张量对象在同一设备上不被重复替换
        cached_ref = crit.class_weights
        preds, batch = _make_synthetic_preds_and_batch(nc=5)
        crit.get_assigned_targets_and_loss(preds, batch)
        assert crit.class_weights is cached_ref

