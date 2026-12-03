# -*- coding: utf-8 -*-
"""cw-core/tools/export_gallery_f32.py — Gallery 模板库离线导出（Python -> 纯 Rust f32）

只读扫描 `YOLO/deep_metric/gallery/<category>/*.png`，用 ArcFace 槽位分类器的
ONNX `embedding` 输出（256 维，L2 归一化）生成 Rust 侧可直接载入的扁平向量库：

    gallery_meta.json   {"schema_version": 2, "dim": 256, "count": N, "entries": [...], ...}
    gallery_vecs.bin    N * dim * 4 字节, row-major, little-endian float32, 已 L2 归一化

Rust 侧对应 `cw_core::vision::GalleryIndex::load(meta, bin)`（纯 f32 余弦点积 Top-K，
零 FAISS / 零 pickle / 零 Python 运行时依赖）。

用法：
    python cw-core/tools/export_gallery_f32.py                     # 全量导出到默认位置
    python cw-core/tools/export_gallery_f32.py --limit 8 --out <dir>
    python cw-core/tools/export_gallery_f32.py --model <arcface.onnx> --gallery <dir>

依赖：onnxruntime + numpy + opencv-python（均在 YOLO/.venv 内，无需 PyTorch）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_GALLERY = REPO_ROOT / "YOLO" / "deep_metric" / "gallery"
DEFAULT_MODEL = REPO_ROOT / "YOLO" / "deep_metric" / "models" / "arcface_slot_classifier.onnx"
DEFAULT_META_MODEL = REPO_ROOT / "YOLO" / "deep_metric" / "models" / "arcface_slot_classifier_meta.json"
DEFAULT_OUT = REPO_ROOT / "cw-core" / "tests" / "data" / "gallery_f32"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect(gallery: Path, limit: int) -> List[Tuple[str, Path]]:
    """按 `<category>/<file>` 收集图片，`limit>0` 时每类最多取 limit 张。"""
    items: List[Tuple[str, Path]] = []
    for category_dir in sorted(p for p in gallery.iterdir() if p.is_dir()):
        files = sorted(
            f for f in category_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES
        )
        if limit > 0:
            files = files[:limit]
        for path in files:
            items.append((category_dir.name, path))
    return items


def _preprocess(images: Sequence[np.ndarray], size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """BGR 列表 -> NCHW float32（对齐 ArcFaceSlotClassifier._preprocess_batch）。"""
    batch = np.empty((len(images), 3, size, size), dtype=np.float32)
    scale = (1.0 / (255.0 * std)).astype(np.float32)
    bias = (-mean / std).astype(np.float32)
    for i, image in enumerate(images):
        if image is None or image.size == 0:
            batch[i] = 0.0
            continue
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        interp = cv2.INTER_AREA if min(image.shape[:2]) > size else cv2.INTER_LINEAR
        image = cv2.resize(image, (size, size), interpolation=interp)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        batch[i] = (rgb * scale + bias).transpose(2, 0, 1)
    return np.ascontiguousarray(batch, dtype=np.float32)


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="导出 Gallery f32 模板库（meta.json + vecs.bin）")
    parser.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY, help="gallery 根目录（含分类子目录）")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="ArcFace ONNX 模型")
    parser.add_argument("--model-meta", type=Path, default=DEFAULT_META_MODEL, help="ArcFace 元数据 JSON")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录")
    parser.add_argument("--limit", type=int, default=0, help="每个分类最多导出的图片数（0 = 全部）")
    parser.add_argument("--batch", type=int, default=16, help="推理 batch 大小")
    args = parser.parse_args(list(argv))

    if not args.gallery.is_dir():
        print(f"[gallery] FATAL: gallery 目录不存在: {args.gallery}", file=sys.stderr)
        return 2
    if not args.model.is_file() or not args.model_meta.is_file():
        print("[gallery] FATAL: ArcFace 模型或元数据缺失", file=sys.stderr)
        return 2

    meta = json.loads(args.model_meta.read_text(encoding="utf-8"))
    size = int(meta["input_size"][0])
    mean = np.asarray(meta["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(meta["std"], dtype=np.float32).reshape(1, 1, 3)

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]
    if len(output_names) < 2:
        print("[gallery] FATAL: 模型缺少 embedding 输出", file=sys.stderr)
        return 2

    items = _collect(args.gallery, max(0, int(args.limit)))
    if not items:
        print("[gallery] FATAL: 未收集到任何图片", file=sys.stderr)
        return 2

    entries: List[Dict[str, Any]] = []
    vectors: List[np.ndarray] = []
    batch_size = max(1, int(args.batch))
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        images = [cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR) for _, p in chunk]
        batch = _preprocess(images, size, mean, std)
        logits, embedding = session.run(output_names[:2], {input_name: batch})
        embedding = np.asarray(embedding, dtype=np.float32)
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        embedding = embedding / norms
        for offset, (category, path) in enumerate(chunk):
            code = path.stem
            entries.append(
                {
                    "index": len(entries),
                    "label": code,
                    "code": code,
                    "category": category,
                    "file": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
                }
            )
            vectors.append(embedding[offset])
        print(f"[gallery] {min(start + batch_size, len(items))}/{len(items)} 已编码")

    matrix = np.ascontiguousarray(np.stack(vectors, axis=0), dtype=np.float32)
    dim = int(matrix.shape[1])
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "gallery_meta.json"
    vec_path = out_dir / "gallery_vecs.bin"
    matrix.tofile(vec_path)

    meta_out = {
        "schema_version": 2,
        "source": str(args.gallery.relative_to(REPO_ROOT)).replace("\\", "/"),
        "model": str(args.model.relative_to(REPO_ROOT)).replace("\\", "/"),
        "model_sha256": _sha256(args.model),
        "dtype": "f32",
        "layout": "row-major N x dim, little-endian",
        "l2_normalized": True,
        "dim": dim,
        "count": len(entries),
        "entries": entries,
        # 扁平视图（兼容其它消费方）
        "labels": [e["label"] for e in entries],
        "categories": [e["category"] for e in entries],
        "file_paths": [e["file"] for e in entries],
    }
    meta_path.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    expected = len(entries) * dim * 4
    actual = vec_path.stat().st_size
    if actual != expected:
        print(f"[gallery] FATAL: 向量字节数不匹配 expected={expected} actual={actual}", file=sys.stderr)
        return 3
    print(
        f"[gallery] OK count={len(entries)} dim={dim} bytes={actual} "
        f"meta={meta_path} vecs={vec_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
