# -*- coding: utf-8 -*-
"""
deep_metric/train_arcface_classifier.py
=======================================
L2 闭集高精度 ArcFace 槽位分类模型 —— 训练 / 验证 / ONNX 导出 / 元数据落盘 一条龙。

用法(在本机 RTX 4070 上):
  python train_arcface_classifier.py --backbone mobilenet_v3_large --size 192 --steps 24000

产出:
  models/arcface_slot_classifier.onnx        单文件双输出 ONNX (opset 17, 动态 batch)
  models/arcface_slot_classifier_meta.json   类目表 / 归一化参数 / 指标 / 延迟
  models/class_index.json                    闭集类目账本(训练与评测共用, 保证类序一致)
  runs/<tag>/best.pt, last.pt, train_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arcface_model import ArcFaceSlotNet, InferenceWrapper, count_parameters, freeze_backbone_prefix  # noqa: E402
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
    SlotRandomizer,
    build_heldout_set,
    build_stress_set,
    SyntheticSlotDataset,
    preprocess_rgb,
)

ONNX_PATH = MODELS_DIR / "arcface_slot_classifier.onnx"
META_PATH = MODELS_DIR / "arcface_slot_classifier_meta.json"
CLASS_INDEX_PATH = MODELS_DIR / "class_index.json"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="L2 ArcFace 槽位分类训练")
    ap.add_argument("--backbone", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "mobilenet_v3_small", "efficientnet_b0", "resnet18"])
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--embed-dim", type=int, default=256)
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
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--export-only", default="", help="跳过训练, 从指定 .pt 重新导出 ONNX")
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


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    tag = args.tag or f"{args.backbone}_{args.size}_{args.steps}"
    run_dir = HERE / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    tax = load_or_build_taxonomy(CLASS_INDEX_PATH)
    summary = taxonomy_summary(tax)
    log(f"闭集账本: {json.dumps(summary, ensure_ascii=False)}")
    num_classes = tax.num_classes

    if args.export_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = build_model(args, num_classes).to(device)
        ckpt_path = Path(args.export_only)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        log(f"已从 {ckpt_path} 载入权重 (step={ckpt.get('step')}), 开始导出 ...")
        vx_hold, vy_hold, _ = build_heldout_set(tax, size=args.size, seed=args.seed + 7, strength=0.25)
        vx_stress, vy_stress = build_stress_set(tax, size=args.size, n_per_class=3, seed=args.seed + 11, strength=1.25, extreme=True)
        final_stress = evaluate(net, vx_stress, vy_stress, device)
        final_hold = evaluate(net, vx_hold, vy_hold, device)
        log(f"导出前评估: stress Top-1={final_stress['top1']*100:.2f}% | heldout Top-1={final_hold['top1']*100:.2f}%")
        export_bundle(net, tax, args, ckpt_path.parent, {"stress": final_stress, "heldout": final_hold},
                      int(ckpt.get("step", -1)), summary, count_parameters(net))
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"训练设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    net = build_model(args, num_classes).to(device)
    n_params = count_parameters(net)
    log(f"骨干={args.backbone} 输入={args.size} 类别={num_classes} 参数={n_params/1e6:.2f}M")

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
        pin_memory=True, persistent_workers=args.workers > 0, prefetch_factor=args.prefetch if args.workers > 0 else None,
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
    # 冻结模块保持 eval 模式 (不更新 BN running stats)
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

    # 用最佳权重做最终评估
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    final_stress = evaluate(net, vx_stress, vy_stress, device)
    final_hold = evaluate(net, vx_hold, vy_hold, device)
    log(f"最终: stress Top-1={final_stress['top1']*100:.2f}% | 真实留出 Top-1={final_hold['top1']*100:.2f}% (best step={best_step})")

    export_bundle(net, tax, args, run_dir, {"stress": final_stress, "heldout": final_hold}, best_step, summary, n_params)
    return 0


def _export_onnx(net: ArcFaceSlotNet, size: int, out_path: Path) -> None:
    net = net.cpu().eval()
    wrapper = InferenceWrapper(net).eval()
    dummy = torch.randn(1, 3, size, size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits", "embedding"],
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
    )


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


def export_bundle(
    net: ArcFaceSlotNet,
    tax: Taxonomy,
    args: argparse.Namespace,
    run_dir: Path,
    metrics: Dict[str, Dict[str, float]],
    best_step: int,
    summary: Dict[str, object],
    n_params: int,
) -> None:
    log("导出 ONNX (opset 17, 动态 batch) ...")
    net_cpu = net.cpu().eval()
    _export_onnx(net_cpu, args.size, ONNX_PATH)
    size_mb = ONNX_PATH.stat().st_size / (1024 * 1024)
    log(f"ONNX 已落盘: {ONNX_PATH} ({size_mb:.2f} MB)")

    # ---- 数值一致性校验 ----
    x = np.random.randn(8, 3, args.size, args.size).astype(np.float32)
    with torch.no_grad():
        t_logits, t_emb = InferenceWrapper(net_cpu).eval()(torch.from_numpy(x))
        t_logits, t_emb = t_logits.numpy(), t_emb.numpy()
    sess_cpu, prov_cpu = _ort_session(ONNX_PATH, "cpu", threads=8)
    o_logits, o_emb = sess_cpu.run(None, {"input": x})
    diff_cpu = float(np.max(np.abs(o_logits - t_logits)))
    diff_emb = float(np.max(np.abs(o_emb - t_emb)))
    log(f"数值校验 torch vs ORT-CPU: logits {diff_cpu:.2e}, embedding {diff_emb:.2e}, providers={prov_cpu}")

    check = {"torch_vs_ort_cpu_logits": diff_cpu, "torch_vs_ort_cpu_embedding": diff_emb}
    sess_cuda = None
    try:
        sess_cuda, prov_cuda = _ort_session(ONNX_PATH, "cuda", threads=8)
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

    # ---- 元数据 ----
    slices = tax.slices()
    meta = {
        "schema_version": "1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_file": ONNX_PATH.name,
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
        "outputs": {
            "logits": f"N x {tax.num_classes} (s*cos, 可直接 softmax 作为校准闭集概率)",
            "embedding": f"N x {args.embed_dim} (L2 归一化 ArcFace 特征)",
        },
        "arcface": {"s": args.arc_s, "m": args.arc_m},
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
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"元数据已落盘: {META_PATH}")


if __name__ == "__main__":
    raise SystemExit(main())
