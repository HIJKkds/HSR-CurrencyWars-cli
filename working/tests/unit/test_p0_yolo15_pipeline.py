# -*- coding: utf-8 -*-
"""
tests/unit/test_p0_yolo15_pipeline.py - P0-1 上游 YOLOv11 15 类统一、P2 检测头与安全重训管线单元测试
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import yaml

_WORKING_ROOT = Path(__file__).resolve().parents[2]
_YOLO_ROOT = _WORKING_ROOT.parent / "YOLO"
for _p in (str(_YOLO_ROOT), str(_WORKING_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _make_minimal_onnx(path: Path, *, num_classes: int = 15, nan_output: bool = False, hw=(128, 128)) -> Path:
    """用 PyTorch 导出最小合法 ONNX 模型用于原子导出与校验单元测试。"""
    import torch.nn as nn

    h, w = hw

    class _TinyDetector(nn.Module):
        def __init__(self, c: int, inject_nan: bool):
            super().__init__()
            self.c = c
            self.inject_nan = inject_nan
            self.conv = nn.Conv2d(3, 4 + c, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.conv(x).flatten(2)  # (B, 4+c, H*W)
            if self.inject_nan:
                y = y * 0.0 + float("nan")
            return y

    mod = _TinyDetector(num_classes, nan_output).eval()
    dummy = torch.zeros(1, 3, h, w, dtype=torch.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        mod,
        dummy,
        str(path),
        input_names=["images"],
        output_names=["output0"],
        opset_version=17,
    )
    return path


# =======================================================================
# 1. 15 类数据集契约硬断言 & 几何/增强超参锁定
# =======================================================================
class TestYolo15ContractAndHyperparams:
    def test_v15_data_yaml_matches_yolo_runtime_class_names(self):
        from core.perception._recognizer.yolo_runtime import CLASS_NAMES
        from training.trainer_common import DEFAULT_YOLO_CLASS_NAMES, validate_dataset_contract

        assert DEFAULT_YOLO_CLASS_NAMES == CLASS_NAMES
        v15_yaml = _YOLO_ROOT / "my_dataset_v15" / "data.yaml"
        assert v15_yaml.is_file()
        cfg = validate_dataset_contract(v15_yaml)
        assert int(cfg["nc"]) == 15

        # 旧 10 类 data.yaml 必须带废弃告警且被契约硬拦截
        legacy_yaml = _YOLO_ROOT / "my_dataset" / "data.yaml"
        if legacy_yaml.is_file():
            assert "DEPRECATED" in legacy_yaml.read_text(encoding="utf-8")
            with pytest.raises(ValueError, match="nc=10"):
                validate_dataset_contract(legacy_yaml)

    def test_validate_dataset_contract_rejects_name_or_order_mismatch(self, tmp_path: Path):
        from core.perception._recognizer.yolo_runtime import CLASS_NAMES
        from training.trainer_common import validate_dataset_contract

        bad_names = dict(CLASS_NAMES)
        bad_names[13], bad_names[14] = bad_names[14], bad_names[13]  # 顺序错位
        bad_yaml = tmp_path / "bad_order.yaml"
        bad_yaml.write_text(
            yaml.safe_dump({"path": str(tmp_path), "train": "train.txt", "val": "val.txt", "nc": 15, "names": bad_names}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="类别名称/顺序"):
            validate_dataset_contract(bad_yaml)

        # run_training / run_weighted_training 入口在加载权重前必须拦截
        from training.train import run_training
        from training.train_weighted import run_weighted_training
        with pytest.raises(ValueError):
            run_training(mode="full", data_yaml=bad_yaml)
        with pytest.raises(ValueError):
            run_weighted_training(data_yaml=bad_yaml)

    def test_locked_geometry_and_safe_augment_hyperparams(self):
        from training.train import build_unified_train_kwargs
        from training.train_weighted import build_weighted_train_kwargs
        from training.trainer_common import validate_train_hyperparams

        kw_w = build_weighted_train_kwargs(
            data_yaml=Path("dummy.yaml"),
            epochs=10,
            batch_size=4,
            imgsz=1280,
            device="cpu",
            runs_dir=Path("runs"),
            name="cand",
            rect=True,
        )
        kw_u = build_unified_train_kwargs(
            data_yaml=Path("dummy.yaml"),
            epochs=10,
            batch_size=4,
            imgsz=1280,
            lr0=0.0015,
            device="cpu",
            runs_dir=Path("runs"),
            name="cand",
            rect=True,
        )
        for kw in (kw_w, kw_u):
            assert kw["fliplr"] == 0.0
            assert kw["flipud"] == 0.0
            assert kw["degrees"] == 0.0
            assert kw["rect"] is True
            assert kw["mosaic"] == pytest.approx(0.2)
            assert kw["close_mosaic"] == 25
            assert kw["scale"] == pytest.approx(0.25)
            assert kw["hsv_h"] == pytest.approx(0.008)
            assert kw["hsv_s"] == pytest.approx(0.25)
            assert kw["hsv_v"] == pytest.approx(0.25)
            assert kw["mixup"] == pytest.approx(0.10)
            assert kw["copy_paste"] == pytest.approx(0.12)
            assert kw["auto_augment"] is None

        for bad_key in ("fliplr", "flipud", "degrees"):
            bad_kw = dict(kw_w)
            bad_kw[bad_key] = 0.5
            with pytest.raises(ValueError, match=bad_key):
                validate_train_hyperparams(bad_kw)


# =======================================================================
# 2. P2 小目标模型构图与前向冒烟
# =======================================================================
class TestYolo11sP2Architecture:
    def test_p2_yaml_builds_four_heads_and_forward_smoke(self):
        from ultralytics import YOLO

        p2_yaml = _YOLO_ROOT / "training" / "yolo11s-p2-15cls.yaml"
        assert p2_yaml.is_file()
        model = YOLO(str(p2_yaml))
        model.model.eval()
        strides = model.model.stride.tolist()
        assert strides == [4.0, 8.0, 16.0, 32.0]
        assert int(model.model.model[-1].nc) == 15

        with torch.no_grad():
            out = model.model(torch.zeros(1, 3, 128, 224))
        y0 = out[0] if isinstance(out, (tuple, list)) else out
        # stride 4,8,16,32 on 128x224 => 32*56 + 16*28 + 8*14 + 4*7 = 2380
        assert tuple(y0.shape) == (1, 19, 2380)
        assert torch.isfinite(y0).all()


# =======================================================================
# 3. 原子安全 ONNX 导出 (失败不覆盖 & 成功原子替换+备份)
# =======================================================================
class TestAtomicExportOnnx:
    def test_atomic_export_rejects_bad_nc_or_nan_without_touching_prod(self, tmp_path: Path):
        from training.trainer_common import atomic_export_onnx

        prod_onnx = tmp_path / "weights" / "best.onnx"
        _make_minimal_onnx(prod_onnx, num_classes=15, hw=(128, 128))
        orig_bytes = prod_onnx.read_bytes()
        orig_sha = hashlib.sha256(orig_bytes).hexdigest()

        # 模拟导出 10 类模型 -> 必须失败且原 prod_onnx 字节完全不变
        with pytest.raises(ValueError, match="19"):
            atomic_export_onnx(
                "dummy.pt",
                prod_onnx,
                imgsz=(128, 128),
                expected_nc=15,
                _export_fn=lambda td, _kw: _make_minimal_onnx(td / "bad10.onnx", num_classes=10, hw=(128, 128)),
            )
        assert hashlib.sha256(prod_onnx.read_bytes()).hexdigest() == orig_sha
        assert not (prod_onnx.parent / "best.tmp.onnx").exists()
        assert not (prod_onnx.parent / "best.bak.onnx").exists()

        # 模拟导出含 NaN 模型 -> 必须失败且原 prod_onnx 字节完全不变
        with pytest.raises(ValueError, match="NaN"):
            atomic_export_onnx(
                "dummy.pt",
                prod_onnx,
                imgsz=(128, 128),
                expected_nc=15,
                _export_fn=lambda td, _kw: _make_minimal_onnx(td / "nan15.onnx", num_classes=15, nan_output=True, hw=(128, 128)),
            )
        assert hashlib.sha256(prod_onnx.read_bytes()).hexdigest() == orig_sha
        assert not (prod_onnx.parent / "best.tmp.onnx").exists()

    def test_atomic_export_success_creates_bak_and_replaces_target(self, tmp_path: Path):
        from training.trainer_common import atomic_export_onnx

        prod_onnx = tmp_path / "weights" / "best.onnx"
        _make_minimal_onnx(prod_onnx, num_classes=15, hw=(128, 128))
        old_bytes = prod_onnx.read_bytes()

        new_src = tmp_path / "new_candidate.onnx"
        _make_minimal_onnx(new_src, num_classes=15, hw=(128, 128))
        new_bytes = new_src.read_bytes()

        out = atomic_export_onnx(
            "dummy.pt",
            prod_onnx,
            imgsz=(128, 128),
            expected_nc=15,
            backup_dir=tmp_path / "weights" / "backups",
            _export_fn=lambda td, _kw: new_src,
        )
        assert out == prod_onnx
        assert prod_onnx.read_bytes() == new_bytes
        bak = prod_onnx.parent / "best.bak.onnx"
        assert bak.is_file() and bak.read_bytes() == old_bytes
        assert not (prod_onnx.parent / "best.tmp.onnx").exists()
        assert len(list((tmp_path / "weights" / "backups").glob("best_backup_*.onnx"))) == 1


# =======================================================================
# 4. DirectOnnxYoloRunner 按类分档置信度与 IoU 门限
# =======================================================================
class TestPerClassThresholds:
    def test_per_class_conf_and_iou_thresholds(self, monkeypatch):
        from core.perception._recognizer.direct_onnx_yolo import DirectOnnxYoloRunner
        from core.perception._recognizer.yolo_runtime import CLASS_NAMES

        pred = np.zeros((1, 30, 19), dtype=np.float32)
        # 0: btn_battle (id=0) score=0.38 -> 被默认 0.45 过滤
        pred[0, 0, :4] = [100, 100, 80, 40]
        pred[0, 0, 4 + 0] = 0.38
        # 1: btn_battle (id=0) score=0.48 -> 保留
        pred[0, 1, :4] = [300, 100, 80, 40]
        pred[0, 1, 4 + 0] = 0.48
        # 2: slot_item (id=8) score=0.22 -> 低于全局 0.25 但 >= slot_item 0.20 保留
        pred[0, 2, :4] = [120, 300, 30, 30]
        pred[0, 2, 4 + 8] = 0.22
        # 3: num_gold (id=3) score=0.27 -> 低于 num_* 0.30 过滤
        pred[0, 3, :4] = [200, 300, 40, 20]
        pred[0, 3, 4 + 3] = 0.27
        # 4: num_hp (id=10) score=0.32 -> >= 0.30 保留
        pred[0, 4, :4] = [260, 300, 40, 20]
        pred[0, 4, 4 + 10] = 0.32
        # 5 & 6: 两个重叠 IoU≈0.54 的 slot_front (id=5) -> slot_front iou=0.60 两者均保留
        pred[0, 5, :4] = [400, 400, 100, 100]
        pred[0, 5, 4 + 5] = 0.90
        pred[0, 6, :4] = [430, 400, 100, 100]
        pred[0, 6, 4 + 5] = 0.85

        stub = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="images", shape=[1, 3, 640, 640], type="tensor(float)")],
            run=lambda _out, _feed: [pred],
        )
        monkeypatch.setattr(
            "core.perception._recognizer.direct_onnx_yolo.create_ort_session",
            lambda *a, **kw: (stub, "CUDAExecutionProvider"),
        )
        runner = DirectOnnxYoloRunner(Path("dummy.onnx"), imgsz=640, class_names=CLASS_NAMES)
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        dets = runner.detect_boxes(frame, conf_thresh=0.25, iou_thresh=0.45)

        by_name = {}
        for cid, conf, box, cname in dets:
            by_name.setdefault(cname, []).append(conf)

        assert len(by_name.get("btn_battle", [])) == 1
        assert by_name["btn_battle"][0] == pytest.approx(0.48, abs=1e-4)
        assert len(by_name.get("slot_item", [])) == 1
        assert "num_gold" not in by_name
        assert len(by_name.get("num_hp", [])) == 1
        assert len(by_name.get("slot_front", [])) == 2

        # 显式传入 btn_battle_conf=0.25 时必须向后兼容放行 0.38
        dets_override = runner.detect_boxes(frame, conf_thresh=0.25, btn_battle_conf=0.25, iou_thresh=0.45)
        assert sum(1 for d in dets_override if d[3] == "btn_battle") == 2


# =======================================================================
# 5. prepare_dataset_v15 补齐、MD5 去重、分组划分、Copy-Paste 与回归门禁
# =======================================================================
class TestPrepareDatasetAndRegressionGate:
    def _build_synthetic_dataset(self, root: Path) -> Path:
        imgs_dir = root / "images"
        lbls_dir = root / "labels"
        imgs_dir.mkdir(parents=True, exist_ok=True)
        lbls_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(7)
        specs = [
            ("snapshot_20261117_190001.png", [(9, 0.25, 0.25, 0.08, 0.08)], True),
            ("snapshot_20261117_190002.png", [(9, 0.25, 0.25, 0.08, 0.08)], "dup_of_0"),
            ("snapshot_20261117_190003.png", [], False),  # 故意缺少 label 文件
            ("snapshot_20261118_200001.png", [(5, 0.50, 0.50, 0.10, 0.12), (8, 0.70, 0.70, 0.06, 0.06)], True),
            ("snapshot_20261119_210001.png", [(13, 0.80, 0.20, 0.10, 0.08)], True),
        ]
        first_img_bytes = None
        for name, boxes, lbl_mode in specs:
            mat = rng.integers(20, 220, size=(240, 320, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".png", mat)
            assert ok
            if lbl_mode == "dup_of_0" and first_img_bytes is not None:
                (imgs_dir / name).write_bytes(first_img_bytes)
            else:
                raw = buf.tobytes()
                if first_img_bytes is None:
                    first_img_bytes = raw
                (imgs_dir / name).write_bytes(raw)
            if lbl_mode:
                txt = "\n".join(f"{c} {x} {y} {w} {h}" for c, x, y, w, h in boxes)
                (lbls_dir / f"{Path(name).stem}.txt").write_text(txt + ("\n" if txt else ""), encoding="utf-8")
        return root

    def test_empty_labels_dedup_group_split_and_copypaste(self, tmp_path: Path):
        from training.prepare_dataset_v15 import (
            collect_dataset_stats,
            copy_paste_augment_long_tail,
            deduplicate_and_resplit,
            extract_session_prefix,
            fill_missing_empty_labels,
            write_v15_data_yaml,
        )

        ds = self._build_synthetic_dataset(tmp_path / "src_ds")
        write_v15_data_yaml(ds)

        fill_res = fill_missing_empty_labels(ds, dry_run=False)
        assert fill_res["missing_before"] == 1
        assert fill_res["created_count"] == 1
        assert (ds / "labels" / "snapshot_20261117_190003.txt").is_file()

        split_res = deduplicate_and_resplit(ds, val_ratio=0.25, seed=42, dry_run=False)
        assert len(split_res["duplicate_md5_groups"]) == 1
        assert split_res["duplicate_images_skipped"] == 1
        assert split_res["unique_md5_images"] == 4
        assert split_res["train_count"] + split_res["val_count"] == 4

        train_groups = {extract_session_prefix(x) for x in (ds / "train.txt").read_text().splitlines() if x.strip()}
        val_groups = {extract_session_prefix(x) for x in (ds / "val.txt").read_text().splitlines() if x.strip()}
        assert train_groups.isdisjoint(val_groups)

        stats = collect_dataset_stats(ds)
        assert stats["total_images"] == 5
        assert stats["missing_labels_count"] == 0
        assert stats["total_boxes"] == 5
        assert stats["cross_split_md5_leaks"] == 0

        # 禁止原地污染
        with pytest.raises(ValueError):
            copy_paste_augment_long_tail(ds, ds)

        # 写入独立增强目录，将存在于 train 的长尾类扩增
        aug_dir = tmp_path / "aug_ds"
        aug_res = copy_paste_augment_long_tail(
            ds,
            aug_dir,
            target_min_boxes=6,
            tail_classes=(9, 13),
            max_synth_images=20,
            seed=42,
        )
        assert aug_res["synth_images_created"] >= 1
        assert (aug_dir / "data.yaml").is_file()
        # 原数据集未被修改
        assert len(list((ds / "images").glob("*.png"))) == 5

    def test_eval_yolo_regression_gate_pass_and_fail(self, tmp_path: Path):
        from training.eval_yolo_regression import evaluate_regression_pair

        img_paths = []
        for idx in range(3):
            p = tmp_path / f"frame_{idx}.png"
            ok, buf = cv2.imencode(".png", np.zeros((120, 160, 3), dtype=np.uint8))
            assert ok
            p.write_bytes(buf.tobytes())
            img_paths.append(p)

        class _StubRunner:
            def __init__(self, dets):
                self._dets = dets
            def detect_boxes(self, frame, **kwargs):
                return list(self._dets)

        good_dets = [
            (5, 0.9, (10, 10, 30, 30), "slot_front"),
            (6, 0.9, (40, 10, 60, 30), "slot_bench"),
            (8, 0.8, (70, 10, 85, 25), "slot_item"),
        ]
        pass_rep = evaluate_regression_pair(_StubRunner(good_dets), _StubRunner(good_dets), img_paths)
        assert pass_rep["gate_passed"] is True
        assert pass_rep["board_occupancy"]["exact_match_rate"] == 1.0
        assert pass_rep["slot_item_check"]["miss_frames_count"] == 0

        # 候选漏掉 slot_item 且少了 slot_bench -> 门禁必须失败
        bad_dets = [(5, 0.9, (10, 10, 30, 30), "slot_front")]
        fail_rep = evaluate_regression_pair(_StubRunner(good_dets), _StubRunner(bad_dets), img_paths)
        assert fail_rep["gate_passed"] is False
        assert fail_rep["slot_item_check"]["miss_frames_count"] == 3
        assert fail_rep["board_occupancy"]["exact_match_rate"] == 0.0
