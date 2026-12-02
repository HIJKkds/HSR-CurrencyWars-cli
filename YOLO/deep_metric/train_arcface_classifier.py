# -*- coding: utf-8 -*-
"""
deep_metric/train_arcface_classifier.py
=======================================
L2 闭集高精度 ArcFace v2 槽位分类模型 —— 训练 / 空槽二分类头 / k-center 多原型 / ONNX 候选导出 / 原子晋升生产。

重要安全原则:
  * 默认导出至候选目录 (如 runs/arcface_v2_candidate/), 绝不自动覆写生产模型 models/arcface_slot_classifier.onnx!
  * 仅在显式传入 --promote-to-prod 或 --promote-only <candidate_dir> 时, 先备份原生产权重至 models/backups/<ts>/,
    再通过临时文件 + os.replace() 原子替换生产文件。

典型用法 (RTX 4070 / CUDA):
  python train_arcface_classifier.py --tag arcface_v2_candidate --sub-centers 3 --adaface --train-empty-head --steps 24000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from arcface_model import (  # noqa: E402
    ArcFaceSlotNet,
    EmptySlotClassifier,
    EmptySlotInferenceWrapper,
    InferenceWrapper,
    count_parameters,
    extract_kcenter_prototypes,
    freeze_backbone_prefix,
    save_prototypes_npz,
)
from arcface_taxonomy import (  # noqa: E402
    MODELS_DIR,
    Taxonomy,
    build_taxonomy,
    load_or_build_taxonomy,
    taxonomy_summary,
)
from slot_randomizer import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    EmptySlotDataset,
    SlotRandomizer,
    SyntheticSlotDataset,
    build_heldout_set,
    build_stress_set,
    preprocess_rgb,
)

PROD_ONNX_PATH = MODELS_DIR / "arcface_slot_classifier.onnx"
PROD_META_PATH = MODELS_DIR / "arcface_slot_classifier_meta.json"
PROD_CLASS_INDEX_PATH = MODELS_DIR / "class_index.json"
EMPTY_HEAD_ONNX_NAME = "empty_slot_head.onnx"
EMPTY_HEAD_META_NAME = "empty_slot_head_meta.json"
PROTOTYPES_NPZ_NAME = "arcface_prototypes.npz"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    shutil.copy2(str(src), str(tmp))
    os.replace(str(tmp), str(dst))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="L2 ArcFace v2 槽位分类 + 64x64 空槽头训练/导出")
    ap.add_argument("--backbone", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "mobilenet_v3_small", "efficientnet_b0", "resnet18"])
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--sub-centers", type=int, default=3, help="Sub-center ArcFace 每类子中心数 K (v2 默认 3)")
    ap.add_argument("--adaface", dest="adaface", action="store_true", default=True, help="启用 AdaFace 质量自适应 margin")
    ap.add_argument("--no-adaface", dest="adaface", action="store_false", help="关闭 AdaFace, 使用固定 margin")
    ap.add_argument("--adaface-h", type=float, default=0.333)
    ap.add_argument("--exclude-empty", dest="exclude_empty", action="store_true", default=True, help="v2 闭集移除 empty 类 (由独立 64x64 空槽头负责)")
    ap.add_argument("--include-empty", dest="exclude_empty", action="store_false", help="v1 兼容模式: empty 留在闭集内")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--lr-backbone", type=float, default=4e-4)
    ap.add_argument("--lr-head", type=float, default=4e-3)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--arc-s", type=float, default=32.0)
    ap.add_argument("--arc-m", type=float, default=0.35)
    ap.add_argument("--arc-m-start", type=float, default=0.10)
    ap.add_argument("--label-smooth", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--freeze-blocks", type=int, default=2)
    ap.add_argument("--aug-strength", type=float, default=1.0)
    ap.add_argument("--mixup-prob", type=float, default=0.12)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-heldout-every", type=int, default=2000)
    ap.add_argument("--val-stress-n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--tag", default="arcface_v2_candidate")
    ap.add_argument("--run-dir", default="", help="训练日志与 checkpoint 目录 (默认 YOLO/deep_metric/runs/<tag>/)")
    ap.add_argument("--out-dir", default="", help="候选导出目录 (默认与 --run-dir 相同)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--export-only", default="", help="跳过主模型训练, 从指定 .pt 重新导出 ONNX 至候选目录")
    # ---- 独立 64x64 空槽二分类头 ----
    ap.add_argument("--train-empty-head", action="store_true", help="一并训练并导出 64x64 独立空槽二分类头 empty_slot_head.onnx")
    ap.add_argument("--empty-head-only", action="store_true", help="仅训练并导出 64x64 独立空槽二分类头")
    ap.add_argument("--empty-size", type=int, default=64)
    ap.add_argument("--empty-steps", type=int, default=2000)
    ap.add_argument("--empty-batch", type=int, default=64)
    ap.add_argument("--empty-lr", type=float, default=2e-3)
    # ---- k-center 多原型导出 ----
    ap.add_argument("--extract-prototypes", dest="extract_prototypes", action="store_true", default=True)
    ap.add_argument("--no-prototypes", dest="extract_prototypes", action="store_false")
    ap.add_argument("--proto-k", type=int, default=4)
    ap.add_argument("--proto-samples", type=int, default=24)
    # ---- 显式晋升生产 ----
    ap.add_argument("--promote-to-prod", action="store_true", help="验证通过后原子备份并替换 models/ 生产模型")
    ap.add_argument("--promote-only", default="", help="直接将指定候选目录原子晋升为生产模型 (不重训)")
    return ap.parse_args(argv)


def build_model(args: argparse.Namespace, num_classes: int) -> ArcFaceSlotNet:
    net = ArcFaceSlotNet(
        num_classes=num_classes,
        backbone=args.backbone,
        embed_dim=args.embed_dim,
        s=args.arc_s,
        m=args.arc_m,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
        sub_centers=int(getattr(args, "sub_centers", 3)),
        adaface=bool(getattr(args, "adaface", True)),
        adaface_h=float(getattr(args, "adaface_h", 0.333)),
    )
    frozen = freeze_backbone_prefix(net, args.freeze_blocks)
    if frozen:
        log(f"冻结浅层特征: {frozen}")
    return net


@torch.no_grad()
def evaluate(net: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device, batch: int = 128) -> Dict[str, float]:
    """在给定 (N,3,H,W) / (N,) 上计算 Top-1 / Top-5 / 平均 margin。"""
    if len(x) == 0:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "margin": 0.0}
    net.eval()
    correct1 = correct5 = 0
    margins: List[float] = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i : i + batch]).to(device, non_blocking=True)
        yb = torch.from_numpy(y[i : i + batch]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _ = net(xb)
        logits = logits.float()
        prob = F.softmax(logits, dim=1)
        top5 = prob.topk(min(5, prob.shape[1]), dim=1)
        correct1 += int((top5.indices[:, 0] == yb).sum().item())
        correct5 += int((top5.indices == yb.unsqueeze(1)).any(dim=1).sum().item())
        if prob.shape[1] > 1:
            margins.extend((top5.values[:, 0] - top5.values[:, 1]).tolist())
    n = len(x)
    return {
        "n": n,
        "top1": round(correct1 / n, 4),
        "top5": round(correct5 / n, 4),
        "margin": round(float(np.mean(margins)) if margins else 0.0, 4),
    }


def cosine_lr(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _export_onnx(net: ArcFaceSlotNet, size: int, out_path: Path) -> None:
    net = net.cpu().eval()
    wrapper = InferenceWrapper(net).eval()
    dummy = torch.randn(1, 3, size, size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    torch.onnx.export(
        wrapper,
        dummy,
        str(tmp_path),
        input_names=["input"],
        output_names=["logits", "embedding"],
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
    )
    os.replace(str(tmp_path), str(out_path))


def _export_empty_head_onnx(net: EmptySlotClassifier, size: int, out_path: Path) -> None:
    net = net.cpu().eval()
    wrapper = EmptySlotInferenceWrapper(net).eval()
    dummy = torch.randn(1, 3, size, size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    torch.onnx.export(
        wrapper,
        dummy,
        str(tmp_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    os.replace(str(tmp_path), str(out_path))


def _ort_session(path: Path, provider: str, threads: int = 8):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(path), so, providers=providers)
    return sess, sess.get_providers()


def _bench(sess, size: int, batch: int, runs: int = 30) -> float:
    x = np.random.randn(batch, 3, size, size).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"input": x})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"input": x})
    return (time.perf_counter() - t0) / runs * 1000.0


def train_and_export_empty_head(
    tax: Taxonomy,
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """训练并导出独立 64x64 空槽二分类头 (empty_slot_head.onnx + empty_slot_head_meta.json)。"""
    size = int(args.empty_size)
    steps = max(1, int(args.empty_steps))
    batch = max(4, int(args.empty_batch))
    net = EmptySlotClassifier().to(device)
    n_params = count_parameters(net)
    log(f"开始训练 64x64 空槽二分类头: size={size}, steps={steps}, batch={batch}, params={n_params}")

    ds = EmptySlotDataset(tax, num_samples=steps * batch, size=size, strength=args.aug_strength, seed=args.seed + 101)
    loader = DataLoader(
        ds,
        batch_size=batch,
        num_workers=args.workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
        persistent_workers=args.workers > 0,
        prefetch_factor=args.prefetch if args.workers > 0 else None,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=float(args.empty_lr), weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()

    # 构建固定验证集 (200 张；单次采样配对 (x, y)，避免二次调用 __getitem__ 导致标签与图像错配！)
    val_ds = EmptySlotDataset(tax, num_samples=200, size=size, strength=1.1, seed=args.seed + 999)
    val_pairs = [val_ds[i] for i in range(len(val_ds))]
    vx = np.stack([p[0] for p in val_pairs]).astype(np.float32)
    vy = np.array([p[1] for p in val_pairs], dtype=np.int64)

    best_acc = -1.0
    best_state = None
    step = 0
    while step < steps:
        for xb, yb in loader:
            if step >= steps:
                break
            lr = cosine_lr(step, steps, max(20, steps // 10), float(args.empty_lr))
            for pg in opt.param_groups:
                pg["lr"] = lr
            net.train()
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = net(xb)
            loss = crit(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % max(50, steps // 5) == 0 or step == steps:
                net.eval()
                with torch.no_grad():
                    v_logits = net(torch.from_numpy(vx).to(device))
                    v_acc = float((v_logits.argmax(dim=1).cpu().numpy() == vy).mean())
                log(f"  [EmptyHead] step={step}/{steps} loss={loss.item():.4f} val_acc={v_acc*100:.2f}%")
                if v_acc >= best_acc:
                    best_acc = v_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    net_cpu = net.cpu().eval()
    ckpt_path = out_dir / "empty_slot_head_best.pt"
    torch.save({"state_dict": net_cpu.state_dict(), "val_acc": best_acc, "size": size}, ckpt_path)

    onnx_out = out_dir / EMPTY_HEAD_ONNX_NAME
    _export_empty_head_onnx(net_cpu, size, onnx_out)
    sess_cpu, _ = _ort_session(onnx_out, "cpu", threads=4)
    x_chk = np.random.randn(4, 3, size, size).astype(np.float32)
    with torch.no_grad():
        t_out = net_cpu(torch.from_numpy(x_chk)).numpy()
    o_out = sess_cpu.run(None, {"input": x_chk})[0]
    max_diff = float(np.max(np.abs(t_out - o_out)))
    lat_b1 = round(_bench(sess_cpu, size, 1, runs=60), 3)
    lat_b10 = round(_bench(sess_cpu, size, 10, runs=40), 3)
    log(f"64x64 空槽头已导出: {onnx_out} (val_acc={best_acc*100:.2f}%, cpu_b1={lat_b1}ms, cpu_b10={lat_b10}ms, diff={max_diff:.2e})")

    meta = {
        "schema_version": "2.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_file": EMPTY_HEAD_ONNX_NAME,
        "input_size": [size, size],
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "classes": ["occupied", "empty"],
        "empty_index": 1,
        "empty_threshold": 0.50,
        "params": n_params,
        "val_acc": round(float(best_acc), 4),
        "latency": {"cpu_b1_ms": lat_b1, "cpu_b10_ms": lat_b10},
        "numeric_diff": max_diff,
    }
    _atomic_write_text(out_dir / EMPTY_HEAD_META_NAME, json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def promote_candidate_to_prod(candidate_dir: Path, prod_dir: Path = MODELS_DIR) -> Dict[str, str]:
    """原子备份现有生产模型, 并将候选目录中的 v2 模型与元数据晋升到生产目录。"""
    candidate_dir = Path(candidate_dir)
    prod_dir = Path(prod_dir)
    cand_onnx = candidate_dir / PROD_ONNX_PATH.name
    cand_meta = candidate_dir / PROD_META_PATH.name
    if not cand_onnx.is_file() or not cand_meta.is_file():
        raise FileNotFoundError(f"候选目录缺少主模型或元数据: {candidate_dir}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = prod_dir / "backups" / ts
    backup_dir.mkdir(parents=True, exist_ok=True)

    artifact_names = [
        PROD_ONNX_PATH.name,
        PROD_META_PATH.name,
        PROD_CLASS_INDEX_PATH.name,
        EMPTY_HEAD_ONNX_NAME,
        EMPTY_HEAD_META_NAME,
        PROTOTYPES_NPZ_NAME,
        "arcface_calibration.json",
    ]
    promoted: Dict[str, str] = {}
    for fname in artifact_names:
        src = candidate_dir / fname
        dst = prod_dir / fname
        if dst.is_file():
            shutil.copy2(str(dst), str(backup_dir / fname))
        if src.is_file():
            _atomic_copy(src, dst)
            promoted[fname] = str(dst)
    log(f"已原子晋升候选模型至生产目录: {prod_dir} (旧版备份于 {backup_dir})")
    return promoted


def export_bundle(
    net: ArcFaceSlotNet,
    tax: Taxonomy,
    args: argparse.Namespace,
    run_dir: Path,
    out_dir: Path,
    metrics: Dict[str, Dict[str, float]],
    best_step: int,
    summary: Dict[str, object],
    n_params: int,
    *,
    empty_head_meta: Optional[Dict[str, Any]] = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_onnx = out_dir / PROD_ONNX_PATH.name
    cand_meta = out_dir / PROD_META_PATH.name
    cand_class_idx = out_dir / PROD_CLASS_INDEX_PATH.name

    tax.save(cand_class_idx)
    log(f"导出候选 ONNX (opset 17, 动态 batch) -> {cand_onnx} ...")
    net_cpu = net.cpu().eval()
    _export_onnx(net_cpu, args.size, cand_onnx)
    size_mb = cand_onnx.stat().st_size / (1024 * 1024)
    log(f"候选 ONNX 已落盘: {cand_onnx} ({size_mb:.2f} MB)")

    # ---- 数值一致性校验 ----
    x = np.random.randn(8, 3, args.size, args.size).astype(np.float32)
    with torch.no_grad():
        t_logits, t_emb = InferenceWrapper(net_cpu).eval()(torch.from_numpy(x))
        t_logits, t_emb = t_logits.numpy(), t_emb.numpy()
    sess_cpu, prov_cpu = _ort_session(cand_onnx, "cpu", threads=8)
    o_logits, o_emb = sess_cpu.run(None, {"input": x})
    diff_cpu = float(np.max(np.abs(o_logits - t_logits)))
    diff_emb = float(np.max(np.abs(o_emb - t_emb)))
    log(f"数值校验 torch vs ORT-CPU: logits {diff_cpu:.2e}, embedding {diff_emb:.2e}, providers={prov_cpu}")

    check: Dict[str, Any] = {"torch_vs_ort_cpu_logits": diff_cpu, "torch_vs_ort_cpu_embedding": diff_emb}
    sess_cuda = None
    try:
        sess_cuda, prov_cuda = _ort_session(cand_onnx, "cuda", threads=8)
        if "CUDAExecutionProvider" in prov_cuda:
            c_logits, c_emb = sess_cuda.run(None, {"input": x})
            check["ort_cpu_vs_cuda_logits"] = float(np.max(np.abs(c_logits - o_logits)))
            check["ort_cpu_vs_cuda_embedding"] = float(np.max(np.abs(c_emb - o_emb)))
            log(f"数值校验 ORT-CPU vs ORT-CUDA: {check['ort_cpu_vs_cuda_logits']:.2e}")
        else:
            check["ort_cpu_vs_cuda_logits"] = None
    except Exception as exc:  # pragma: no cover - 无 GPU 环境
        log(f"CUDA EP 不可用: {exc}")
        check["ort_cpu_vs_cuda_logits"] = None

    # ---- 延迟实测 ----
    lat: Dict[str, Optional[float]] = {"cpu_threads": 8}
    lat["cpu_batch10_ms"] = round(_bench(sess_cpu, args.size, 10), 2)
    lat["cpu_batch1_ms"] = round(_bench(sess_cpu, args.size, 1), 2)
    if sess_cuda is not None and "CUDAExecutionProvider" in sess_cuda.get_providers():
        lat["cuda_batch10_ms"] = round(_bench(sess_cuda, args.size, 10), 2)
        lat["cuda_batch1_ms"] = round(_bench(sess_cuda, args.size, 1), 2)
    log(f"延迟: CPU b10={lat['cpu_batch10_ms']}ms b1={lat['cpu_batch1_ms']}ms | CUDA b10={lat.get('cuda_batch10_ms')}ms b1={lat.get('cuda_batch1_ms')}ms")

    # ---- k-center 多原型提取 (K=4) ----
    proto_file = None
    proto_count = 0
    if getattr(args, "extract_prototypes", True):
        try:
            log(f"提取 k-center 多原型 (K={args.proto_k}, samples/class={args.proto_samples}) ...")
            proto_bundle = extract_kcenter_prototypes(
                net_cpu,
                tax,
                size=args.size,
                device=torch.device("cpu"),
                k=int(args.proto_k),
                samples_per_class=int(args.proto_samples),
                seed=int(args.seed) + 333,
            )
            proto_path = save_prototypes_npz(proto_bundle, out_dir / PROTOTYPES_NPZ_NAME)
            proto_file = proto_path.name
            proto_count = int(proto_bundle["prototypes"].shape[0])
            log(f"多原型特征库已落盘: {proto_path} (total_prototypes={proto_count})")
        except Exception as exc:
            log(f"k-center 多原型提取失败 (跳过): {exc}")

    # ---- 元数据 ----
    slices = tax.slices()
    empty_head_exists = (out_dir / EMPTY_HEAD_ONNX_NAME).is_file()
    meta = {
        "schema_version": "2.0" if (int(getattr(args, "sub_centers", 1)) > 1 or bool(getattr(args, "adaface", False)) or bool(slices.get("specials"))) else "1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_file": cand_onnx.name,
        "backbone": args.backbone,
        "input_size": [args.size, args.size],
        "input_layout": "NCHW float32 / RGB",
        "preprocess": "BGR->RGB, cv2.resize((size,size), INTER_AREA), /255, (x-mean)/std",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "embedding_dim": args.embed_dim,
        "num_classes": tax.num_classes,
        "class_names": [c.code for c in tax.classes],
        "class_display_names": [c.name for c in tax.classes],
        "class_categories": [c.category for c in tax.classes],
        "class_roster_ids": [c.roster_id for c in tax.classes],
        "class_aliases": {c.code: list(c.aliases) for c in tax.classes},
        "category_slices": slices,
        "empty_index": slices["empty"][0] if slices["empty"] else None,
        "empty_head_file": EMPTY_HEAD_ONNX_NAME if empty_head_exists else None,
        "empty_head_meta_file": EMPTY_HEAD_META_NAME if (out_dir / EMPTY_HEAD_META_NAME).is_file() else None,
        "empty_head_metrics": empty_head_meta,
        "prototypes_file": proto_file,
        "prototype_k": int(args.proto_k) if proto_file else None,
        "prototype_count": proto_count,
        "outputs": {
            "logits": f"N x {tax.num_classes} (s*max_k cos)",
            "embedding": f"N x {args.embed_dim} (L2 归一化 ArcFace 特征)",
        },
        "arcface": {
            "s": args.arc_s,
            "m": args.arc_m,
            "sub_centers": int(getattr(args, "sub_centers", 1)),
            "adaface": bool(getattr(args, "adaface", False)),
            "adaface_h": float(getattr(args, "adaface_h", 0.333)),
        },
        "taxonomy_summary": summary,
        "training": {
            "steps": args.steps,
            "best_step": best_step,
            "batch": args.batch,
            "seed": args.seed,
            "aug_strength": args.aug_strength,
            "mixup_prob": args.mixup_prob,
            "label_smoothing": args.label_smooth,
            "freeze_blocks": args.freeze_blocks,
            "lr_backbone": args.lr_backbone,
            "lr_head": args.lr_head,
            "params": n_params,
            "run_dir": str(run_dir),
            "out_dir": str(out_dir),
        },
        "metrics": {
            "val_stress_top1": metrics["stress"]["top1"],
            "val_stress_top5": metrics["stress"]["top5"],
            "val_stress_n": metrics["stress"]["n"],
            "val_heldout_top1": metrics["heldout"]["top1"],
            "val_heldout_n": metrics["heldout"]["n"],
        },
        "latency": lat,
        "numeric_check": check,
        "onnx": {"opset": 17, "dynamic_batch": True, "size_mb": round(size_mb, 3)},
    }
    _atomic_write_text(cand_meta, json.dumps(meta, ensure_ascii=False, indent=1))
    log(f"候选元数据已落盘: {cand_meta}")

    if getattr(args, "promote_to_prod", False):
        promote_candidate_to_prod(out_dir, MODELS_DIR)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.promote_only:
        promote_candidate_to_prod(Path(args.promote_only), MODELS_DIR)
        return 0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    tag = args.tag or f"{args.backbone}_{args.size}_{args.steps}"
    run_dir = Path(args.run_dir) if getattr(args, "run_dir", "") else (HERE / "runs" / tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cand_class_idx = out_dir / "class_index.json"
    if args.export_only:
        ckpt_path = Path(args.export_only)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args") or {}
        if "sub_centers" in ckpt_args:
            args.sub_centers = int(ckpt_args["sub_centers"])
        else:
            # 检查权重形状自动推断 v1 vs v2
            w_head = (ckpt.get("state_dict") or {}).get("head.weight")
            args.sub_centers = int(w_head.shape[1]) if (w_head is not None and w_head.ndim == 3) else 1
        args.adaface = bool(ckpt_args.get("adaface", False))
        args.exclude_empty = bool(ckpt_args.get("exclude_empty", args.sub_centers > 1))
        tax = build_taxonomy(exclude_empty_from_closed_set=args.exclude_empty)
        tax.save(cand_class_idx)
        summary = taxonomy_summary(tax)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = build_model(args, tax.num_classes).to(device)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        log(f"已从 {ckpt_path} 载入权重 (step={ckpt.get('step')}, K={args.sub_centers}, adaface={args.adaface}) ...")
        vx_hold, vy_hold, _ = build_heldout_set(tax, size=args.size, seed=args.seed + 7, strength=0.25)
        vx_stress, vy_stress = build_stress_set(tax, size=args.size, n_per_class=3, seed=args.seed + 11, strength=1.25, extreme=True)
        final_stress = evaluate(net, vx_stress, vy_stress, device)
        final_hold = evaluate(net, vx_hold, vy_hold, device)
        log(f"导出前评估: stress Top-1={final_stress['top1']*100:.2f}% | heldout Top-1={final_hold['top1']*100:.2f}%")
        empty_meta = None
        if args.train_empty_head:
            empty_meta = train_and_export_empty_head(tax, args, out_dir, device)
        export_bundle(
            net, tax, args, ckpt_path.parent, out_dir,
            {"stress": final_stress, "heldout": final_hold},
            int(ckpt.get("step", -1)), summary, count_parameters(net),
            empty_head_meta=empty_meta,
        )
        return 0

    tax = build_taxonomy(exclude_empty_from_closed_set=bool(args.exclude_empty))
    tax.save(cand_class_idx)
    summary = taxonomy_summary(tax)
    log(f"闭集账本 (候选): {json.dumps(summary, ensure_ascii=False)}")
    num_classes = tax.num_classes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"训练设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    if args.empty_head_only:
        train_and_export_empty_head(tax, args, out_dir, device)
        return 0

    log_path = run_dir / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    net = build_model(args, num_classes).to(device)
    n_params = count_parameters(net)
    log(f"骨干={args.backbone} 输入={args.size} 类别={num_classes} K={args.sub_centers} AdaFace={args.adaface} 参数={n_params/1e6:.2f}M")

    # ---- 验证集 (固定, 不参与训练) ----
    log("构建验证集: 真实留出视角 + 合成压测子集 ...")
    t0 = time.time()
    vx_hold, vy_hold, _ = build_heldout_set(tax, size=args.size, seed=args.seed + 7, strength=0.25)
    log(f"  真实留出视角: {vx_hold.shape[0]} 张 ({time.time()-t0:.1f}s)")
    vx_stress, vy_stress = build_stress_set(
        tax, size=args.size, n_per_class=args.val_stress_n, seed=args.seed + 11, strength=1.25, extreme=True
    )
    log(f"  合成压测子集: {vx_stress.shape[0]} 张")

    # ---- 训练数据流 ----
    ds = SyntheticSlotDataset(
        tax, num_samples=args.steps * args.batch, size=args.size,
        strength=args.aug_strength, seed=args.seed, mixup_prob=args.mixup_prob,
    )
    loader = DataLoader(
        ds, batch_size=args.batch, num_workers=args.workers, drop_last=True,
        pin_memory=(device.type == "cuda"), persistent_workers=args.workers > 0, prefetch_factor=args.prefetch if args.workers > 0 else None,
    )

    params_backbone, params_head = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("features."):
            params_backbone.append(p)
        else:
            params_head.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": params_backbone, "lr": args.lr_backbone},
            {"params": params_head, "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smooth)

    best_score = -1.0
    best_step = -1
    ema_loss = None
    ema_acc = None
    started = time.time()
    step = 0
    frozen_modules = [m for m in net.features.children()][: args.freeze_blocks] if args.freeze_blocks > 0 else []

    try:
        while step < args.steps:
            for xb, yb in loader:
                if step >= args.steps:
                    break
                progress = step / max(1, args.steps)
                net.head.set_margin(args.arc_m_start + (args.arc_m - args.arc_m_start) * min(1.0, progress / 0.3))
                lr_b = cosine_lr(step, args.steps, args.warmup, args.lr_backbone)
                lr_h = cosine_lr(step, args.steps, args.warmup, args.lr_head)
                opt.param_groups[0]["lr"] = lr_b
                opt.param_groups[1]["lr"] = lr_h

                net.train()
                for m in frozen_modules:
                    m.eval()
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    logits, _ = net(xb, yb)
                    loss = crit(logits.float(), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 5.0)
                scaler.step(opt)
                scaler.update()

                with torch.no_grad():
                    acc = (logits.float().argmax(dim=1) == yb).float().mean().item()
                ema_loss = loss.item() if ema_loss is None else 0.98 * ema_loss + 0.02 * loss.item()
                ema_acc = acc if ema_acc is None else 0.98 * ema_acc + 0.02 * acc
                step += 1

                if step % 100 == 0:
                    speed = step / max(1e-6, time.time() - started)
                    eta = (args.steps - step) / max(1e-6, speed)
                    log(
                        f"step {step}/{args.steps} loss={ema_loss:.3f} train_acc={ema_acc*100:.1f}% "
                        f"m={net.head.m:.2f} lr={lr_h:.2e} {speed:.1f}it/s eta={eta/60:.1f}min"
                    )
                    with open(log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"step": step, "loss": ema_loss, "train_acc": ema_acc, "m": net.head.m}) + "\n")

                if step % args.val_every == 0 or step == args.steps:
                    vs = evaluate(net, vx_stress, vy_stress, device)
                    if step % args.val_heldout_every == 0 or step == args.steps:
                        vh = evaluate(net, vx_hold, vy_hold, device)
                    else:
                        vh = {"top1": float("nan"), "n": len(vx_hold)}
                    score = 0.5 * vs["top1"] + 0.5 * (vh["top1"] if not math.isnan(vh["top1"]) else vs["top1"])
                    log(
                        f"  [VAL] step={step} stress_top1={vs['top1']*100:.2f}% (n={vs['n']}) "
                        f"heldout_top1={vh['top1']*100:.2f}% (n={vh['n']}) score={score:.4f}"
                    )
                    with open(log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"step": step, "val_stress": vs, "val_heldout": vh}) + "\n")
                    torch.save({"state_dict": net.state_dict(), "args": vars(args), "step": step}, run_dir / "last.pt")
                    if score > best_score:
                        best_score = score
                        best_step = step
                        torch.save({"state_dict": net.state_dict(), "args": vars(args), "step": step, "score": score}, run_dir / "best.pt")
                        log(f"  [BEST] 新最佳 (score={score:.4f}) 已保存")
    except KeyboardInterrupt:
        log("训练被中断, 使用当前权重继续导出")

    if not (run_dir / "best.pt").exists():
        torch.save({"state_dict": net.state_dict(), "args": vars(args), "step": step}, run_dir / "best.pt")

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    final_stress = evaluate(net, vx_stress, vy_stress, device)
    final_hold = evaluate(net, vx_hold, vy_hold, device)
    log(f"最终: stress Top-1={final_stress['top1']*100:.2f}% | 真实留出 Top-1={final_hold['top1']*100:.2f}% (best step={best_step})")

    empty_meta = None
    if args.train_empty_head:
        empty_meta = train_and_export_empty_head(tax, args, out_dir, device)

    export_bundle(
        net, tax, args, run_dir, out_dir, {"stress": final_stress, "heldout": final_hold},
        best_step, summary, n_params, empty_head_meta=empty_meta,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
