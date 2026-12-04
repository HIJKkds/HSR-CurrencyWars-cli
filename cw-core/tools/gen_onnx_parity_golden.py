# -*- coding: utf-8 -*-
"""tools/gen_onnx_parity_golden.py — 生成 Rust ONNX 对拍金标准（只读复用仓库内真实 Python 参考实现）。
产出只写 cw-core/tests/data/ 下的 3 组 JSON + f32 张量；用法：python cw-core/tools/gen_onnx_parity_golden.py
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOCHESS_DIR, MODELS = REPO_ROOT / "autochess", REPO_ROOT / "YOLO" / "deep_metric" / "models"
OUT_DIR = REPO_ROOT / "cw-core" / "tests" / "data"
YOLO_ONNX = REPO_ROOT / "YOLO" / "runs" / "my_model" / "weights" / "best_cpu.onnx"
ARCFACE_ONNX, ARCFACE_META = MODELS / "arcface_slot_classifier.onnx", MODELS / "arcface_slot_classifier_meta.json"
EMPTY_ONNX, EMPTY_META = MODELS / "empty_slot_head.onnx", MODELS / "empty_slot_head_meta.json"
LINEUP_ONNX, LINEUP_META = AUTOCHESS_DIR / "data/ml/models/lineup_ranker.onnx", AUTOCHESS_DIR / "data/ml/models/lineup_ranker.meta.json"
YOLO_IMAGES = ["autochess/captures/bad_cases/special_unknown_20261203_161557.png", "autochess/captures/bad_cases/unknown_timeout_20261203_141724.png", "autochess/captures/bad_cases/special_unknown_20261130_221851.png"]
ARCFACE_CROP_IMAGE, ARCFACE_SLOT_CLASS = YOLO_IMAGES[0], "slot_bench"
ARCFACE_NORM_BOXES: List[Tuple[float, float, float, float]] = [(0.10, 0.30, 0.22, 0.62), (0.34, 0.30, 0.46, 0.62), (0.58, 0.30, 0.70, 0.62), (0.82, 0.30, 0.94, 0.62)]
LINEUP_SEED, LINEUP_ROWS, LINEUP_DIM = 20261203, 10, 40
GENERATED_BY = "cw-core/tools/gen_onnx_parity_golden.py"
def _rel(path) -> str:
    path = Path(path) if Path(path).is_absolute() else REPO_ROOT / Path(path)
    try: return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError: return path.resolve().as_posix()
def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
def _write_f32_bin(path: Path, arr: np.ndarray) -> None:
    np.ascontiguousarray(arr, dtype="<f4").tofile(path)
def _read_img_bgr(rel_path: str) -> np.ndarray:
    import cv2
    abs_path, img = REPO_ROOT / rel_path, None
    img = cv2.imdecode(np.fromfile(str(abs_path), dtype=np.uint8), cv2.IMREAD_COLOR) if abs_path.is_file() else None
    assert img is not None and img.size > 0, f"[golden] FATAL: image not found or undecodable: {abs_path}"
    return img
def _versions() -> Dict[str, str]:
    import cv2, onnxruntime as ort
    return {"python": ".".join(str(x) for x in sys.version_info[:3]), "onnxruntime": str(ort.__version__), "opencv": str(cv2.__version__), "numpy": str(np.__version__)}
def _letterbox(runner: Any, h: int, w: int, imgsz: int) -> Tuple[float, int, int, int, int]:
    """复刻 _preprocess 的 letterbox 几何，返回 (scale, left, top, nw, nh)。"""
    fixed_hw = getattr(runner, "_fixed_hw", None)
    if fixed_hw:
        th, tw = fixed_hw
        r = min(th / float(h), tw / float(w))
        nw, nh, pad_w, pad_h = int(round(w * r)), int(round(h * r)), tw - int(round(w * r)), th - int(round(h * r))
    else:
        r = min(imgsz / float(h), imgsz / float(w))
        nw, nh = int(round(w * r)), int(round(h * r))
        pad_w, pad_h = (32 - nw % 32) % 32, (32 - nh % 32) % 32
    return float(r), pad_w // 2, pad_h // 2, nw, nh
def gen_yolo_golden(out_dir: Path) -> Dict[str, Any]:
    sys.path.insert(0, str(AUTOCHESS_DIR))
    from core.perception._recognizer.direct_onnx_yolo import DEFAULT_CLASS_CONF_THRESHOLDS, DEFAULT_CLASS_IOU_THRESHOLDS, DirectOnnxYoloRunner
    from core.perception._recognizer.yolo_runtime import CLASS_NAMES
    runner = DirectOnnxYoloRunner(YOLO_ONNX, device="cpu", imgsz=800, class_names=CLASS_NAMES)
    images_out: List[Dict[str, Any]] = []
    for idx, rel_path in enumerate(YOLO_IMAGES):
        img = _read_img_bgr(rel_path)
        h, w = img.shape[:2]
        blob, scale, pad_x, pad_y = runner._preprocess(img, 800)
        r_chk, left_chk, top_chk, nw, nh = _letterbox(runner, h, w, 800)
        assert abs(float(scale) - r_chk) < 1e-12 and int(pad_x) == left_chk and int(pad_y) == top_chk, f"letterbox mismatch: {rel_path}"
        runner.detect_boxes(img, conf_thresh=0.25, iou_thresh=0.45)  # 预热
        t0 = time.perf_counter()
        dets = runner.detect_boxes(img, conf_thresh=0.25, iou_thresh=0.45)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if idx == 0:
            _write_f32_bin(out_dir / "yolo_input_0.f32.bin", np.ascontiguousarray(blob, dtype="<f4"))
        images_out.append(dict(path=rel_path, width=int(w), height=int(h), latency_ms=round(float(latency_ms), 2), letterbox=dict(scale=float(scale), pad_x=int(pad_x), pad_y=int(pad_y), in_w=int(nw), in_h=int(nh)), detections=[dict(class_id=int(c), label=str(n), confidence=float(p), box=[int(v) for v in b]) for (c, p, b, n) in dets]))
    assert dict(runner.class_conf_thresholds) == dict(DEFAULT_CLASS_CONF_THRESHOLDS) and dict(runner.class_iou_thresholds) == dict(DEFAULT_CLASS_IOU_THRESHOLDS), "thresholds drifted"
    payload: Dict[str, Any] = dict(generated_by=GENERATED_BY, **_versions(), model=_rel(YOLO_ONNX), input_name=str(runner.input_name), imgsz=800, fixed_hw=[int(runner._fixed_hw[0]), int(runner._fixed_hw[1])] if runner._fixed_hw else None, conf_thresh=0.25, iou_thresh=0.45, class_names=[str(CLASS_NAMES[i]) for i in sorted(CLASS_NAMES)], class_conf_thresholds={str(k): float(v) for k, v in runner.class_conf_thresholds.items()}, class_iou_thresholds={str(k): float(v) for k, v in runner.class_iou_thresholds.items()}, images=images_out)
    _write_json(out_dir / "yolo_parity.json", payload)
    return payload
def _norm_box_to_pixels(box: Sequence[float], w: int, h: int) -> List[int]:
    x1, y1 = max(0, min(w - 1, int(round(float(box[0]) * w)))), max(0, min(h - 1, int(round(float(box[1]) * h))))
    x2, y2 = int(round(float(box[2]) * w)), int(round(float(box[3]) * h))
    return [x1, y1, max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))]
def gen_arcface_golden(out_dir: Path) -> Dict[str, Any]:
    sys.path.insert(0, str(MODELS.parent))
    from arcface_onnx import ArcFaceSlotClassifier
    clf = ArcFaceSlotClassifier()
    assert clf.empty_sess is not None, "empty-slot head was not loaded"
    img = _read_img_bgr(ARCFACE_CROP_IMAGE)
    h_img, w_img = img.shape[:2]
    boxes = [_norm_box_to_pixels(nb, w_img, h_img) for nb in ARCFACE_NORM_BOXES]
    crops = [np.ascontiguousarray(img[y1:y2, x1:x2].copy()) for (x1, y1, x2, y2) in boxes] + [np.full((100, 100, 3), 128, dtype=np.uint8)]  # 末条为纯中灰合成用例
    descs = [dict(image=ARCFACE_CROP_IMAGE, box=b, synthetic=None) for b in boxes] + [dict(image=None, box=[0, 0, 100, 100], synthetic="solid_gray")]
    mask = clf._allowed_bool_mask(ARCFACE_SLOT_CLASS)
    arc_cases: List[Dict[str, Any]] = []
    empty_cases: List[Dict[str, Any]] = []
    for i, (crop, desc) in enumerate(zip(crops, descs)):
        tensor, etensor = clf.preprocess([crop]), clf._preprocess_batch([crop], 64, clf.empty_mean, clf.empty_std)
        assert tensor.shape == (1, 3, 192, 192) and etensor.shape == (1, 3, 64, 64), f"unexpected tensor shape case{i}"
        _write_f32_bin(out_dir / f"arcface_case{i}_tensor.f32.bin", tensor)
        _write_f32_bin(out_dir / f"empty_case{i}_tensor.f32.bin", etensor)
        logits, emb = clf.forward([crop])
        logits_row, emb_row = np.asarray(logits[0], dtype=np.float32), np.asarray(emb[0], dtype=np.float32)
        top_item = clf.classify([crop], ARCFACE_SLOT_CLASS, top_k=1)[0][0]
        top1_id = int(np.argmax(np.where(mask, logits_row, np.float32(-1e9))))
        assert str(clf.class_names[top1_id]) == str(top_item["code"]), f"top1 id/code mismatch case{i}"
        elogits = np.asarray(clf.empty_sess.run(None, {clf.empty_input_name: etensor})[0], dtype=np.float32).reshape(-1)
        empty_prob = float(clf.predict_empty_probs([crop])[0])
        arc_cases.append(dict(crop=desc, tensor_bin=f"arcface_case{i}_tensor.f32.bin", logits=[float(v) for v in logits_row], embedding=[float(v) for v in emb_row], top1_class_id=top1_id, top1_code=str(top_item["code"]), softmax_prob=float(top_item["prob"])))
        empty_cases.append(dict(crop=desc, tensor_bin=f"empty_case{i}_tensor.f32.bin", logits=[float(v) for v in elogits], empty_prob=empty_prob, is_empty=bool(empty_prob >= 0.5)))
    payload: Dict[str, Any] = dict(generated_by=GENERATED_BY, **_versions(), arcface=dict(model=_rel(ARCFACE_ONNX), meta=_rel(ARCFACE_META), input_name=str(clf.input_name), output_names=[str(n) for n in clf.output_names], input_size=int(clf.size), mean=[float(v) for v in np.asarray(clf.mean).reshape(-1)], std=[float(v) for v in np.asarray(clf.std).reshape(-1)], num_classes=int(clf.num_classes), embedding_dim=int(clf.embedding_dim), slot_class=ARCFACE_SLOT_CLASS, cases=arc_cases), empty_head=dict(model=_rel(EMPTY_ONNX), meta=_rel(EMPTY_META), input_name=str(clf.empty_input_name), input_size=int(clf.empty_size), mean=[float(v) for v in np.asarray(clf.empty_mean).reshape(-1)], std=[float(v) for v in np.asarray(clf.empty_std).reshape(-1)], empty_index=int(clf.empty_index), empty_threshold=float(clf.empty_threshold), cases=empty_cases))
    _write_json(out_dir / "arcface_parity.json", payload)
    return payload
def _build_lineup_features(rng: np.random.Generator) -> np.ndarray:
    """10 行确定性 40 维特征：5 行均匀、4 行稀疏旗标、1 行带越界值。"""
    def sparse(k: int) -> np.ndarray:
        row, flag_pos = rng.random(LINEUP_DIM), rng.choice(LINEUP_DIM, size=k, replace=False)
        out, cont_pos = np.empty(LINEUP_DIM, dtype=np.float32), [p for p in range(LINEUP_DIM) if p not in set(flag_pos.tolist())]
        out[flag_pos] = (rng.random(k) >= 0.4).astype(np.float32)
        out[cont_pos] = row[cont_pos].astype(np.float32)
        return out
    rows = [rng.random(LINEUP_DIM).astype(np.float32) for _ in range(5)]
    rows += [np.clip(sparse(k), 0.0, 1.0).astype(np.float32) for k in (24, 26, 22, 25)]
    outlier = sparse(24).astype(np.float32)
    outlier[7], outlier[23], outlier[31] = np.float32(-0.25), np.float32(1.75), np.float32(-0.5)
    x = np.stack(rows + [outlier], axis=0).astype(np.float32)
    assert x.shape == (LINEUP_ROWS, LINEUP_DIM), f"lineup matrix shape {x.shape}"
    return np.ascontiguousarray(x, dtype=np.float32)
def gen_lineup_golden(out_dir: Path) -> Dict[str, Any]:
    import onnxruntime as ort
    feature_names = [str(n) for n in json.loads(LINEUP_META.read_text(encoding="utf-8"))["feature_names"]]
    assert len(feature_names) == LINEUP_DIM, "meta feature_names length mismatch"
    x = _build_lineup_features(np.random.default_rng(LINEUP_SEED))
    _write_f32_bin(out_dir / "lineup_features.f32.bin", x)
    sess = ort.InferenceSession(str(LINEUP_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    assert in_name == "features", f"unexpected lineup input name {in_name!r}"
    scores = np.asarray(sess.run(None, {in_name: x})[0], dtype=np.float32).reshape(LINEUP_ROWS)
    payload: Dict[str, Any] = dict(generated_by=GENERATED_BY, **_versions(), model=_rel(LINEUP_ONNX), meta=_rel(LINEUP_META), input_name=in_name, feature_names=feature_names, feature_dim=LINEUP_DIM, count=LINEUP_ROWS, features_bin="lineup_features.f32.bin", cases=[dict(features=[float(v) for v in x[i]], score=float(scores[i])) for i in range(LINEUP_ROWS)])
    _write_json(out_dir / "lineup_ranker_parity.json", payload)
    return payload
def main() -> int:
    t0 = time.perf_counter(); OUT_DIR.mkdir(parents=True, exist_ok=True)
    yolo, arc, lineup = gen_yolo_golden(OUT_DIR), gen_arcface_golden(OUT_DIR), gen_lineup_golden(OUT_DIR)
    print(f"[golden] yolo images={len(yolo['images'])} arcface cases={len(arc['arcface']['cases'])} lineup cases={len(lineup['cases'])} elapsed={time.perf_counter() - t0:.2f}s out={OUT_DIR}")
    return 0
if __name__ == "__main__": raise SystemExit(main())
