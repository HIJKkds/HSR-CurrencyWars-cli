# -*- coding: utf-8 -*-
"""tools/gen_onnx_parity_golden.py - 生成 Rust ONNX 对拍测试所需的金标准参考数据

本脚本以只读方式复用仓库内**真实的** Python 参考实现（不做重写），把推理结果固化为 JSON +
裸 f32 张量，供 `cw-core` 的 Rust 对拍测试逐位比对：

  1. YOLO 检测器  ->  cw-core/tests/data/yolo_parity.json
                      cw-core/tests/data/yolo_input_0.f32.bin   (NCHW [1,3,544,960])
        参考实现: autochess/core/perception/_recognizer/direct_onnx_yolo.py::DirectOnnxYoloRunner
  2. ArcFace + 空槽头  ->  cw-core/tests/data/arcface_parity.json
                      cw-core/tests/data/arcface_case{i}_tensor.f32.bin  (1,3,192,192)
                      cw-core/tests/data/empty_case{i}_tensor.f32.bin    (1,3,64,64)
        参考实现: YOLO/deep_metric/arcface_onnx.py::ArcFaceSlotClassifier
  3. LineupRanker  ->  cw-core/tests/data/lineup_ranker_parity.json
                      cw-core/tests/data/lineup_features.f32.bin        (10,40)
        模型: autochess/data/ml/models/lineup_ranker.onnx

只写 `cw-core/tests/data/` 下的新文件；`autochess/`、`YOLO/` 等一律只读。
所有 float 以 Python repr 全精度写出（不做任何 round）。模型与图片路径均以仓库根目录为基准。

用法（仓库根目录或 cw-core/ 目录下均可）：
    python cw-core/tools/gen_onnx_parity_golden.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# cw-core/tools/gen_onnx_parity_golden.py -> tools -> cw-core -> <repo root>
REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOCHESS_DIR = REPO_ROOT / "autochess"
DEEPMETRIC_DIR = REPO_ROOT / "YOLO" / "deep_metric"
OUT_DIR = REPO_ROOT / "cw-core" / "tests" / "data"

# ---- 只读输入 ----
YOLO_ONNX = REPO_ROOT / "YOLO" / "runs" / "my_model" / "weights" / "best_cpu.onnx"
ARCFACE_ONNX = DEEPMETRIC_DIR / "models" / "arcface_slot_classifier.onnx"
ARCFACE_META = DEEPMETRIC_DIR / "models" / "arcface_slot_classifier_meta.json"
EMPTY_ONNX = DEEPMETRIC_DIR / "models" / "empty_slot_head.onnx"
EMPTY_META = DEEPMETRIC_DIR / "models" / "empty_slot_head_meta.json"
LINEUP_ONNX = AUTOCHESS_DIR / "data" / "ml" / "models" / "lineup_ranker.onnx"
LINEUP_META = AUTOCHESS_DIR / "data" / "ml" / "models" / "lineup_ranker.meta.json"

YOLO_IMAGES = [
    "autochess/captures/bad_cases/special_unknown_20261203_161557.png",
    "autochess/captures/bad_cases/unknown_timeout_20261203_141724.png",
    "autochess/captures/bad_cases/special_unknown_20261130_221851.png",
]
ARCFACE_CROP_IMAGE = "autochess/captures/bad_cases/special_unknown_20261203_161557.png"
ARCFACE_NORM_BOXES: List[Tuple[float, float, float, float]] = [
    (0.10, 0.30, 0.22, 0.62),
    (0.34, 0.30, 0.46, 0.62),
    (0.58, 0.30, 0.70, 0.62),
    (0.82, 0.30, 0.94, 0.62),
]
ARCFACE_SLOT_CLASS = "slot_bench"
LINEUP_SEED = 20261203
LINEUP_ROWS = 10
LINEUP_DIM = 40

GENERATED_BY = "cw-core/tools/gen_onnx_parity_golden.py"


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def _rel(path: Path | str) -> str:
    """把绝对/相对路径统一成相对仓库根目录的 POSIX 风格字符串。"""
    p = Path(path)
    if not p.is_absolute():
        p = (REPO_ROOT / p)
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def _read_img_bgr(rel_path: str) -> np.ndarray:
    """非 ASCII 路径安全读图（cv2.imdecode + np.fromfile）。"""
    import cv2

    abs_path = REPO_ROOT / rel_path
    if not abs_path.is_file():
        raise SystemExit(f"[golden] FATAL: image not found: {abs_path}")
    buf = np.fromfile(str(abs_path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise SystemExit(f"[golden] FATAL: cv2.imdecode failed: {abs_path}")
    return img


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_f32_bin(path: Path, arr: np.ndarray) -> int:
    """写入裸 little-endian float32（C 连续），返回字节数。"""
    le = np.ascontiguousarray(arr, dtype="<f4")
    le.tofile(path)
    return path.stat().st_size


def _versions() -> Dict[str, str]:
    import cv2
    import onnxruntime as ort

    return {
        "python": ".".join(str(x) for x in sys.version_info[:3]),
        "onnxruntime": str(ort.__version__),
        "opencv": str(cv2.__version__),
        "numpy": str(np.__version__),
    }


# --------------------------------------------------------------------------- #
# B1. YOLO
# --------------------------------------------------------------------------- #
def _letterbox_params(runner: Any, h: int, w: int, imgsz: int) -> Tuple[float, int, int, int, int]:
    """逐行复刻 DirectOnnxYoloRunner._preprocess 的 letterbox 几何，返回 (scale, left, top, nw, nh)。"""
    fixed_hw = getattr(runner, "_fixed_hw", None)
    if fixed_hw is not None:
        th, tw = fixed_hw
        r = min(th / float(h), tw / float(w))
        nw, nh = int(round(w * r)), int(round(h * r))
        pad_w, pad_h = tw - nw, th - nh
    else:
        r = min(imgsz / float(h), imgsz / float(w))
        nw, nh = int(round(w * r)), int(round(h * r))
        pad_w = (32 - (nw % 32)) % 32
        pad_h = (32 - (nh % 32)) % 32
    top = pad_h // 2
    left = pad_w // 2
    return float(r), int(left), int(top), int(nw), int(nh)


def gen_yolo_golden(out_dir: Path) -> Dict[str, Any]:
    import cv2  # noqa: F401  (确保 _read_img_bgr 的依赖已被固定导入)

    sys.path.insert(0, str(AUTOCHESS_DIR))
    from core.perception._recognizer.direct_onnx_yolo import (  # noqa: E402
        DEFAULT_CLASS_CONF_THRESHOLDS,
        DEFAULT_CLASS_IOU_THRESHOLDS,
        DirectOnnxYoloRunner,
    )
    from core.perception._recognizer.yolo_runtime import CLASS_NAMES  # noqa: E402

    runner = DirectOnnxYoloRunner(
        YOLO_ONNX, device="cpu", imgsz=800, class_names=CLASS_NAMES
    )

    images_out: List[Dict[str, Any]] = []
    for idx, rel_path in enumerate(YOLO_IMAGES):
        img = _read_img_bgr(rel_path)
        h, w = img.shape[:2]

        # letterbox 几何：直接走参考实现的 _preprocess 取回 (scale, left, top)，
        # 同时用同一段代码复算 nw/nh 并交叉校验，避免任何几何漂移。
        blob, scale, pad_x, pad_y = runner._preprocess(img, 800)
        r_chk, left_chk, top_chk, nw, nh = _letterbox_params(runner, h, w, 800)
        if abs(float(scale) - r_chk) > 1e-12 or int(pad_x) != left_chk or int(pad_y) != top_chk:
            raise SystemExit(
                f"[golden] FATAL: letterbox mismatch for {rel_path}: "
                f"_preprocess=({scale}, {pad_x}, {pad_y}) vs recomputed=({r_chk}, {left_chk}, {top_chk})"
            )

        # 预热一次（图 0 顺便用来落 NCHW blob），再做计时 run 取金标准输出。
        warm = runner.detect_boxes(img, conf_thresh=0.25, iou_thresh=0.45)
        t0 = time.perf_counter()
        dets = runner.detect_boxes(img, conf_thresh=0.25, iou_thresh=0.45)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if len(warm) != len(dets):
            raise SystemExit(
                f"[golden] FATAL: non-deterministic warmup vs timed pass for {rel_path} "
                f"({len(warm)} vs {len(dets)} detections)"
            )

        if idx == 0:
            # 与 detect_boxes 内部完全相同的预处理调用，落盘 NCHW f32，
            # 让 Rust 侧可以脱离检测器单独验证 letterbox + /255 + BGR->RGB 的数值。
            blob2 = np.ascontiguousarray(blob, dtype="<f4")
            fixed_hw = getattr(runner, "_fixed_hw", None)
            expect = (1, 3, int(fixed_hw[0]), int(fixed_hw[1])) if fixed_hw else None
            if expect is not None and blob2.shape != expect:
                raise SystemExit(
                    f"[golden] FATAL: unexpected yolo input blob shape {blob2.shape} (expected {expect})"
                )
            if blob2.dtype != np.float32:
                raise SystemExit(f"[golden] FATAL: yolo blob dtype {blob2.dtype} != float32")
            nbytes = _write_f32_bin(out_dir / "yolo_input_0.f32.bin", blob2)
            print(
                f"[golden] yolo_input_0.f32.bin shape={blob2.shape} "
                f"bytes={nbytes} min={float(blob2.min()):.6f} max={float(blob2.max()):.6f}"
            )

        dets_out = [
            {
                "class_id": int(cid),
                "label": str(cname),
                "confidence": float(conf),
                "box": [int(v) for v in box],
            }
            for (cid, conf, box, cname) in dets
        ]
        images_out.append(
            {
                "path": rel_path,
                "width": int(w),
                "height": int(h),
                "letterbox": {
                    "scale": float(scale),
                    "pad_x": int(pad_x),
                    "pad_y": int(pad_y),
                    "in_w": int(nw),
                    "in_h": int(nh),
                },
                "detections": dets_out,
                "latency_ms": round(float(latency_ms), 2),
            }
        )
        print(
            f"[golden] yolo {rel_path}: {w}x{h} detections={len(dets_out)} "
            f"letterbox(scale={scale:.7f}, pad_x={pad_x}, pad_y={pad_y}, in_w={nw}, in_h={nh}) "
            f"latency={latency_ms:.2f}ms"
        )

    class_ids = sorted(CLASS_NAMES)
    payload: Dict[str, Any] = {
        "generated_by": GENERATED_BY,
        **_versions(),
        "model": _rel(YOLO_ONNX),
        "input_name": str(runner.input_name),
        "imgsz": 800,
        "fixed_hw": [int(runner._fixed_hw[0]), int(runner._fixed_hw[1])] if runner._fixed_hw else None,
        "conf_thresh": 0.25,
        "iou_thresh": 0.45,
        "class_names": [str(CLASS_NAMES[i]) for i in class_ids],
        "class_conf_thresholds": {
            str(k): float(v) for k, v in runner.class_conf_thresholds.items()
        },
        "class_iou_thresholds": {
            str(k): float(v) for k, v in runner.class_iou_thresholds.items()
        },
        "images": images_out,
    }
    # 记录生成时实际生效的门限来源：构造器必须原样继承参考实现的内置默认字典
    if dict(runner.class_conf_thresholds) != dict(DEFAULT_CLASS_CONF_THRESHOLDS):
        raise SystemExit(
            "[golden] FATAL: runner class_conf_thresholds drifted from DEFAULT_CLASS_CONF_THRESHOLDS"
        )
    if dict(runner.class_iou_thresholds) != dict(DEFAULT_CLASS_IOU_THRESHOLDS):
        raise SystemExit(
            "[golden] FATAL: runner class_iou_thresholds drifted from DEFAULT_CLASS_IOU_THRESHOLDS"
        )

    _write_json(out_dir / "yolo_parity.json", payload)
    return payload


# --------------------------------------------------------------------------- #
# B2. ArcFace + empty-slot head
# --------------------------------------------------------------------------- #
def _norm_box_to_pixels(box: Sequence[float], w: int, h: int) -> List[int]:
    x1 = int(round(float(box[0]) * w))
    y1 = int(round(float(box[1]) * h))
    x2 = int(round(float(box[2]) * w))
    y2 = int(round(float(box[3]) * h))
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return [x1, y1, x2, y2]


def gen_arcface_golden(out_dir: Path) -> Dict[str, Any]:
    sys.path.insert(0, str(DEEPMETRIC_DIR))
    from arcface_onnx import ArcFaceSlotClassifier  # noqa: E402

    clf = ArcFaceSlotClassifier()
    if clf.empty_sess is None:
        raise SystemExit("[golden] FATAL: empty-slot head was not loaded by ArcFaceSlotClassifier")

    img = _read_img_bgr(ARCFACE_CROP_IMAGE)
    h_img, w_img = img.shape[:2]

    cases: List[Dict[str, Any]] = []
    for nb in ARCFACE_NORM_BOXES:
        x1, y1, x2, y2 = _norm_box_to_pixels(nb, w_img, h_img)
        crop = np.ascontiguousarray(img[y1:y2, x1:x2].copy())
        if crop.shape[0] < 32 or crop.shape[1] < 32:
            raise SystemExit(f"[golden] FATAL: crop too small {crop.shape} for box {nb}")
        cases.append(
            {
                "crop": {
                    "image": ARCFACE_CROP_IMAGE,
                    "box": [x1, y1, x2, y2],
                    "synthetic": None,
                },
                "_crop": crop,
            }
        )
    # 合成用例：100x100 纯中灰（(128,128,128)），检验归一化/边界数值行为
    gray = np.full((100, 100, 3), 128, dtype=np.uint8)
    cases.append(
        {
            "crop": {
                "image": None,
                "box": [0, 0, 100, 100],
                "synthetic": "solid_gray",
            },
            "_crop": gray,
        }
    )

    arc_cases: List[Dict[str, Any]] = []
    empty_cases: List[Dict[str, Any]] = []
    mask = clf._allowed_bool_mask(ARCFACE_SLOT_CLASS)
    for i, case in enumerate(cases):
        crop = case.pop("_crop")

        tensor = clf.preprocess([crop])
        if tensor.shape != (1, 3, 192, 192):
            raise SystemExit(f"[golden] FATAL: arcface tensor shape {tensor.shape}")
        tb = f"arcface_case{i}_tensor.f32.bin"
        _write_f32_bin(out_dir / tb, tensor)

        logits, emb = clf.forward([crop])
        logits_row = np.asarray(logits[0], dtype=np.float32)
        emb_row = np.asarray(emb[0], dtype=np.float32)
        if logits_row.shape != (180,) or emb_row.shape != (256,):
            raise SystemExit(
                f"[golden] FATAL: unexpected arcface out shapes {logits.shape} {emb.shape}"
            )

        top_item = clf.classify([crop], ARCFACE_SLOT_CLASS, top_k=1)[0][0]
        masked = np.where(mask, logits_row, np.float32(-1e9))
        top1_id = int(np.argmax(masked))
        if str(clf.class_names[top1_id]) != str(top_item["code"]):
            raise SystemExit(
                f"[golden] FATAL: top1 id/code mismatch for case{i}: "
                f"{top1_id}/{clf.class_names[top1_id]} vs {top_item['code']}"
            )

        etensor = clf._preprocess_batch([crop], 64, clf.empty_mean, clf.empty_std)
        if etensor.shape != (1, 3, 64, 64):
            raise SystemExit(f"[golden] FATAL: empty tensor shape {etensor.shape}")
        etb = f"empty_case{i}_tensor.f32.bin"
        _write_f32_bin(out_dir / etb, etensor)

        elogits = np.asarray(
            clf.empty_sess.run(None, {clf.empty_input_name: etensor})[0], dtype=np.float32
        )
        elogits_row = elogits.reshape(-1)
        if elogits_row.shape != (2,):
            raise SystemExit(f"[golden] FATAL: unexpected empty-head out shape {elogits.shape}")
        empty_prob = float(clf.predict_empty_probs([crop])[0])

        arc_cases.append(
            {
                "crop": dict(case["crop"]),
                "tensor_bin": tb,
                "logits": [float(v) for v in logits_row],
                "embedding": [float(v) for v in emb_row],
                "top1_class_id": top1_id,
                "top1_code": str(top_item["code"]),
                "softmax_prob": float(top_item["prob"]),
            }
        )
        empty_cases.append(
            {
                "crop": dict(case["crop"]),
                "tensor_bin": etb,
                "logits": [float(v) for v in elogits_row],
                "empty_prob": empty_prob,
                "is_empty": bool(empty_prob >= 0.5),
            }
        )
        print(
            f"[golden] arcface case{i} {case['crop']['synthetic'] or case['crop']['box']}: "
            f"top1={top_item['code']}(id={top1_id}) p={float(top_item['prob']):.6f} "
            f"empty_prob={empty_prob:.6f} is_empty={bool(empty_prob >= 0.5)}"
        )

    payload: Dict[str, Any] = {
        "generated_by": GENERATED_BY,
        **_versions(),
        "arcface": {
            "model": _rel(ARCFACE_ONNX),
            "meta": _rel(ARCFACE_META),
            "input_name": str(clf.input_name),
            "output_names": [str(n) for n in clf.output_names],
            "input_size": int(clf.size),
            "mean": [float(v) for v in np.asarray(clf.mean).reshape(-1)],
            "std": [float(v) for v in np.asarray(clf.std).reshape(-1)],
            "num_classes": int(clf.num_classes),
            "embedding_dim": int(clf.embedding_dim),
            "slot_class": ARCFACE_SLOT_CLASS,
            "cases": arc_cases,
        },
        "empty_head": {
            "model": _rel(EMPTY_ONNX),
            "meta": _rel(EMPTY_META),
            "input_name": str(clf.empty_input_name),
            "input_size": int(clf.empty_size),
            "mean": [float(v) for v in np.asarray(clf.empty_mean).reshape(-1)],
            "std": [float(v) for v in np.asarray(clf.empty_std).reshape(-1)],
            "empty_index": int(clf.empty_index),
            "empty_threshold": float(clf.empty_threshold),
            "cases": empty_cases,
        },
    }
    _write_json(out_dir / "arcface_parity.json", payload)
    return payload


# --------------------------------------------------------------------------- #
# B3. Lineup ranker
# --------------------------------------------------------------------------- #
def _build_lineup_features(rng: np.random.Generator) -> np.ndarray:
    """10 行确定性 40 维特征：5 行均匀[0,1]，4 行稀疏旗标+连续量（clip 到[0,1]），1 行越界值。"""
    rows: List[np.ndarray] = []

    for _ in range(5):  # 5 行: uniform [0,1]
        rows.append(rng.random(LINEUP_DIM).astype(np.float32))

    def _sparse_row(k_flags: int) -> np.ndarray:
        row = rng.random(LINEUP_DIM)
        flag_pos = rng.choice(LINEUP_DIM, size=k_flags, replace=False)
        flags = np.zeros(LINEUP_DIM, dtype=np.float32)
        flags[flag_pos] = (rng.random(k_flags) >= 0.4).astype(np.float32)
        cont_pos = [p for p in range(LINEUP_DIM) if p not in set(flag_pos.tolist())]
        cont = row[cont_pos].astype(np.float32)
        out = np.empty(LINEUP_DIM, dtype=np.float32)
        out[flag_pos] = flags[flag_pos]
        out[cont_pos] = cont
        return out

    for k_flags in (24, 26, 22, 25):  # 4 行: 稀疏 0/1 旗标 + 连续量，clip 到 [0,1]
        rows.append(np.clip(_sparse_row(k_flags), 0.0, 1.0).astype(np.float32))

    # 1 行: 刻意带越界值（-0.25 / 1.75），检验 Rust 侧未裁剪处理
    outlier = _sparse_row(24).astype(np.float32)
    outlier[7] = np.float32(-0.25)
    outlier[23] = np.float32(1.75)
    outlier[31] = np.float32(-0.5)
    rows.append(outlier)

    x = np.stack(rows, axis=0).astype(np.float32)
    if x.shape != (LINEUP_ROWS, LINEUP_DIM):
        raise SystemExit(f"[golden] FATAL: lineup feature matrix shape {x.shape}")
    return np.ascontiguousarray(x, dtype=np.float32)


def gen_lineup_golden(out_dir: Path) -> Dict[str, Any]:
    import onnxruntime as ort

    meta = json.loads(LINEUP_META.read_text(encoding="utf-8"))
    feature_names = [str(n) for n in meta["feature_names"]]
    if len(feature_names) != LINEUP_DIM:
        raise SystemExit(
            f"[golden] FATAL: meta feature_names len {len(feature_names)} != {LINEUP_DIM}"
        )

    x = _build_lineup_features(np.random.default_rng(LINEUP_SEED))
    nbytes = _write_f32_bin(out_dir / "lineup_features.f32.bin", x)

    sess = ort.InferenceSession(str(LINEUP_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    if in_name != "features":
        raise SystemExit(f"[golden] FATAL: unexpected lineup input name {in_name!r}")
    raw = sess.run(None, {in_name: x})[0]
    scores = np.asarray(raw, dtype=np.float32).reshape(LINEUP_ROWS)

    cases = [
        {"features": [float(v) for v in x[i]], "score": float(scores[i])}
        for i in range(LINEUP_ROWS)
    ]
    payload: Dict[str, Any] = {
        "generated_by": GENERATED_BY,
        **_versions(),
        "model": _rel(LINEUP_ONNX),
        "meta": _rel(LINEUP_META),
        "input_name": in_name,
        "feature_names": feature_names,
        "feature_dim": LINEUP_DIM,
        "count": LINEUP_ROWS,
        "features_bin": "lineup_features.f32.bin",
        "cases": cases,
    }
    _write_json(out_dir / "lineup_ranker_parity.json", payload)
    print(
        f"[golden] lineup: {LINEUP_ROWS}x{LINEUP_DIM} bin_bytes={nbytes} "
        f"scores[0]={float(scores[0]):.9f} scores[-1]={float(scores[-1]):.9f}"
    )
    return payload


# --------------------------------------------------------------------------- #
def main() -> int:
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    yolo = gen_yolo_golden(out_dir)
    arc = gen_arcface_golden(out_dir)
    lineup = gen_lineup_golden(out_dir)

    print("[golden] ---- summary ----")
    for im in yolo["images"]:
        first = im["detections"][0] if im["detections"] else None
        print(
            f"[golden] yolo {Path(im['path']).name}: {len(im['detections'])} dets; "
            f"first={first}"
        )
    print(
        f"[golden] arcface top1={[c['top1_code'] for c in arc['arcface']['cases']]} "
        f"empty_prob={[round(c['empty_prob'], 6) for c in arc['empty_head']['cases']]}"
    )
    print(f"[golden] lineup scores={[round(c['score'], 6) for c in lineup['cases']]}")
    print(f"[golden] out_dir={out_dir} elapsed={time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())