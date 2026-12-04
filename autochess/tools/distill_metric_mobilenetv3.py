# -*- coding: utf-8 -*-
"""把 DINOv2-Small 教师蒸馏为轻量 MobileNetV3 度量 ONNX。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import ensure_paths, get_logger, load_json, save_json
ensure_paths(); import random, shutil, time
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]; YOLO_ROOT = PROJECT_ROOT.parent / "YOLO"
GALLERY_DIR = YOLO_ROOT / "deep_metric" / "gallery"; MODELS_DIR = YOLO_ROOT / "deep_metric" / "models"
ONNX_OUT = MODELS_DIR / "metric_mobilenetv3.onnx"; ONNX_BAK = MODELS_DIR / "metric_mobilenetv3.pre_distill.bak.onnx"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3); IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
def _augment_slot_bgr(img, *, strong=True):
    h, w = img.shape[:2]; out = img.copy()
    if strong and h >= 24 and w >= 24:
        x1, y1 = int(round(w * random.uniform(-0.08, 0.10))), int(round(h * random.uniform(-0.08, 0.10))); x2, y2 = int(round(w * random.uniform(0.90, 1.08))), int(round(h * random.uniform(0.90, 1.08)))
        if x2 - x1 >= max(16, int(w * 0.65)) and y2 - y1 >= max(16, int(h * 0.65)):
            pad_l, pad_t, pad_r, pad_b = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
            out = cv2.copyMakeBorder(out, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE) if (pad_l or pad_t or pad_r or pad_b) else out
            out = out[y1 + pad_t:y2 + pad_t, x1 + pad_l:x2 + pad_l]
    if strong and random.random() < 0.80:
        out = np.clip(out.astype(np.float32) * random.uniform(0.84, 1.18) + random.uniform(-16.0, 16.0), 0, 255).astype(np.uint8)
        if random.random() < 0.45: out = cv2.cvtColor(np.clip(cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32) * np.array([1.0, random.uniform(0.85, 1.18), 1.0], dtype=np.float32), 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    oh, ow = out.shape[:2]
    if strong and random.random() < 0.35 and oh >= 32 and ow >= 32: sy1, sy2 = int(oh * 0.76), int(oh * 0.93); sx1, sx2 = int(ow * random.uniform(0.25, 0.38)), int(ow * random.uniform(0.62, 0.75)); cv2.ellipse(out, ((sx1 + sx2) // 2, (sy1 + sy2) // 2), (max(3, (sx2 - sx1) // 2), max(2, (sy2 - sy1) // 2)), 0, 0, 360, (120, 225, 255) if random.random() < 0.8 else (255, 225, 140), -1)
    if strong and random.random() < 0.25 and oh >= 32 and ow >= 32: cv2.rectangle(out, (int(ow * 0.58), int(oh * 0.24)), (int(ow * 0.96), int(oh * 0.44)), (35, 35, 215), -1) if random.random() < 0.5 else cv2.rectangle(out, (int(ow * 0.76), int(oh * 0.02)), (int(ow * 0.98), int(oh * 0.28)), (20, 20, 20), -1)
    if strong and random.random() < 0.40: dw = max(24, int(ow * random.uniform(0.45, 0.85))); dh = max(24, int(oh * random.uniform(0.45, 0.85))); return cv2.resize(cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA), (128, 128), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(out, (128, 128), interpolation=cv2.INTER_AREA)
def _bgr_to_tensor(bgr_128):
    return ((cv2.cvtColor(bgr_128, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0) - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
class DistilledMobileNetV3Student(nn.Module):
    def __init__(self, teacher_dim=384):
        super().__init__(); base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT); self.features = base.features; self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Linear(576, 576), nn.BatchNorm1d(576), nn.Hardswish(inplace=True), nn.Linear(576, 576)); self.teacher_proj = nn.Linear(576, teacher_dim, bias=False)
    def forward_embed(self, x): f = self.pool(self.features(x)).flatten(1); return F.normalize(f + 0.5 * self.head(f), p=2, dim=1)
    def forward(self, x): return self.forward_embed(x)
class ExportWrapper(nn.Module):
    def __init__(self, student): super().__init__(); self.features = student.features; self.pool = student.pool; self.head = student.head
    def forward(self, x): f = self.pool(self.features(x)).flatten(1); return F.normalize(f + 0.5 * self.head(f), p=2, dim=1)
def _load_gallery_dataset():
    meta = load_json(GALLERY_DIR / "gallery_meta_dinov2.json"); teacher_feats = np.load(GALLERY_DIR / "gallery_features_dinov2.npz")["features"].astype(np.float32); alias_map = load_json(GALLERY_DIR / "character_alias.json"); images, class_keys, t_vecs = [], [], []
    for fp_rel, raw_lbl, cat, tvec in zip(meta["file_paths"], meta["labels"], meta["categories"], teacher_feats):
        fp = GALLERY_DIR / fp_rel; im = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_COLOR) if fp.is_file() else None
        if im is None or im.size == 0: continue
        if "empty" in (base_lbl := str(raw_lbl).strip()).lower(): ckey = f"{cat}::empty"
        else: root_lbl = base_lbl.split("_v")[0].rstrip("0123456789") if base_lbl not in alias_map else base_lbl; ckey = f"{'char' if 'character' in str(cat) else cat}::{alias_map.get(base_lbl) or alias_map.get(root_lbl) or base_lbl}"
        tn = float(np.linalg.norm(tvec)); images.append(im); class_keys.append(ckey); t_vecs.append(tvec / tn if tn > 1e-6 else tvec)
    uniq_classes = sorted(set(class_keys)); c2id = {c: i for i, c in enumerate(uniq_classes)}; return images, [c2id[c] for c in class_keys], np.stack(t_vecs, axis=0), {i: c for c, i in c2id.items()}
def _harvest_real_crops(class_to_id):
    from core.perception.recognizer import LiveGameRecognizer
    frame_paths = [p for folder in (PROJECT_ROOT / "data" / "ml" / "live_match_logs", PROJECT_ROOT / "captures" / "bad_cases") if folder.exists() for ext in ("*.jpg", "*.png") for p in sorted(folder.rglob(ext)) if "settlement" not in p.name.lower() and "synthetic" not in p.name.lower()][:26]
    if not frame_paths: return [], [], []
    rec = LiveGameRecognizer(device="cuda", backbone_type="dinov2"); me = rec.metric_engine; real_imgs, real_cids, real_tvecs = [], [], []
    for fp in frame_paths:
        if (im := cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_COLOR)) is None or im.size == 0 or im.shape[0] < 400: continue
        for d in rec.recognize(im, run_ocr=False, run_metric=True, skip_if_static=False)["detections"]:
            cn = d["class_name"]; sim = float(d.get("similarity") or 0.0); name = str(d.get("name") or "").strip()
            if cn not in ("slot_front", "slot_bench", "slot_shop", "slot_item") or d.get("is_empty") or sim < 0.78 or not name or name == "empty": continue
            ckey = f"{'items' if cn == 'slot_item' else 'char'}::{name}"
            if ckey not in class_to_id: continue
            x1, y1, x2, y2 = d["box"]; crop = im[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 24: continue
            if (tvec := me.extract_feature(crop)) is None: continue
            tv = np.asarray(tvec, dtype=np.float32).ravel(); tn = float(np.linalg.norm(tv))
            if tn > 1e-6: real_imgs.append(crop.copy()); real_cids.append(class_to_id[ckey]); real_tvecs.append(tv / tn)
    return real_imgs, real_cids, real_tvecs
def train_and_export(epochs=160, batch_size=64, lr=1.5e-3):
    t_start = time.perf_counter(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"[Distill] Device: {device}")
    gal_imgs, gal_cids, gal_tvecs, id2c = _load_gallery_dataset(); c2id = {v: k for k, v in id2c.items()}; num_classes = len(id2c)
    print(f"[Distill] Loaded gallery: {len(gal_imgs)} templates across {num_classes} canonical classes")
    real_imgs, real_cids, real_tvecs = _harvest_real_crops(c2id); print(f"[Distill] Harvested real live-game crops (DINOv2 teacher sim>=0.78): {len(real_imgs)}")
    all_imgs = gal_imgs + real_imgs; all_cids = gal_cids + real_cids; all_tvecs = np.concatenate([gal_tvecs, np.stack(real_tvecs, axis=0)], axis=0) if real_tvecs else gal_tvecs
    n_total = len(all_imgs); teacher_dim = all_tvecs.shape[1]; student = DistilledMobileNetV3Student(teacher_dim=teacher_dim).to(device)
    proto = nn.Parameter(F.normalize(torch.randn(num_classes, 576, device=device), p=2, dim=1))
    optimizer = torch.optim.AdamW([{"params": student.features.parameters(), "lr": lr * 0.5, "weight_decay": 1e-4}, {"params": student.head.parameters(), "lr": lr, "weight_decay": 1e-4}, {"params": student.teacher_proj.parameters(), "lr": lr, "weight_decay": 1e-4}, {"params": [proto], "lr": lr * 2.0, "weight_decay": 0.0}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02); scale_s, margin_m = 24.0, 0.25; indices = list(range(n_total))
    for ep in range(1, epochs + 1):
        student.train(); random.shuffle(indices); ep_loss = 0.0; ep_acc = 0.0; n_batches = 0
        for start in range(0, n_total, batch_size):
            batch_idx = indices[start:start + batch_size]
            if len(batch_idx) < 4: continue
            xs, ys, ts = [], [], []
            for bi in batch_idx:
                img_b = all_imgs[bi]; xs.append(_bgr_to_tensor(_augment_slot_bgr(img_b, strong=(random.random() < 0.85)))); ys.append(all_cids[bi]); ts.append(all_tvecs[bi])
                if bi < len(gal_imgs): xs.append(_bgr_to_tensor(_augment_slot_bgr(img_b, strong=True))); ys.append(all_cids[bi]); ts.append(all_tvecs[bi])
            x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device, non_blocking=True); y_t = torch.tensor(ys, dtype=torch.long, device=device); t_t = torch.from_numpy(np.stack(ts, axis=0)).to(device, non_blocking=True)
            emb = student.forward_embed(x_t); cos_sim = emb @ F.normalize(proto, p=2, dim=1).T; one_hot = F.one_hot(y_t, num_classes=num_classes).float()
            loss = F.cross_entropy(scale_s * (cos_sim - one_hot * margin_m), y_t, label_smoothing=0.03) + 2.5 * (1.0 - (F.normalize(student.teacher_proj(emb), p=2, dim=1) * t_t).sum(dim=1)).mean() + 3.0 * F.mse_loss(emb @ emb.T, t_t @ t_t.T)
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0); optimizer.step()
            with torch.no_grad(): acc = (cos_sim.argmax(dim=1) == y_t).float().mean().item()
            ep_loss += float(loss.item()); ep_acc += acc; n_batches += 1
        scheduler.step()
        if ep in (1, 20, 50, 100, 140, epochs): print(f"  Epoch {ep:3d}/{epochs} | loss={ep_loss/max(1,n_batches):.4f} | top1_acc={ep_acc/max(1,n_batches)*100:.2f}% | elapsed={time.perf_counter()-t_start:.1f}s")
    if ONNX_OUT.exists() and not ONNX_BAK.exists(): shutil.copy2(ONNX_OUT, ONNX_BAK); print(f"[Distill] Backed up original -> {ONNX_BAK.name}")
    export_model = ExportWrapper(student).eval().cpu()
    torch.onnx.export(export_model, torch.randn(1, 3, 128, 128), str(ONNX_OUT), export_params=True, opset_version=17, do_constant_folding=True, input_names=["input"], output_names=["embedding"], dynamic_axes={"input": {0: "batch_size"}, "embedding": {0: "batch_size"}})
    print(f"[Distill] Exported distilled ONNX -> {ONNX_OUT} ({ONNX_OUT.stat().st_size/1024/1024:.2f} MB)")
    from deep_metric.metric_engine import DeepMetricEngine
    DeepMetricEngine(gallery_dir=str(GALLERY_DIR), device="cpu", backbone_type="mobilenet_v3").refresh_gallery(force=True)
    print(f"[Distill] Rebuilt MobileNetV3 gallery index in {time.perf_counter()-t_start:.1f}s total!")
if __name__ == "__main__":
    train_and_export()
