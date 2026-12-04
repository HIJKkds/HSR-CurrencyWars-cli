# -*- coding: utf-8 -*-
"""三个 YOLO 调试脚本共用的 argparse / 取图 / 权重 / 指标打印底座。"""
import argparse, sys; from collections import Counter; from pathlib import Path; from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
YOLO_ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(YOLO_ROOT)); IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def make_parser(description: str, positional: bool = False, infer: bool = False) -> argparse.ArgumentParser:
    """argparse 构造器：可选 image 位置参数与 --weights / --conf / --imgsz。"""; parser = argparse.ArgumentParser(description=description)
    if positional: parser.add_argument("image", nargs="?", default=None, help="待测试图片路径 (缺省时自动从 val.txt 选取首张有效图片)")
    if infer:
        parser.add_argument("--weights", default=None, help="模型权重路径 (缺省优先 runs/my_model/weights/best.pt)"); parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值 (默认: 0.25)")
        parser.add_argument("--imgsz", type=int, default=960, help="推理输入尺寸 (默认: 960)")
    return parser

def banner(title: str, lines: Iterable[str] = (), width: int = 65, blank: bool = True) -> None:
    """打印 '=' 横幅 + 标题 + 明细行（blank=True 时补一个空行）。"""; print("\n".join(["=" * width, title, "=" * width, *lines, *([""] if blank else [])]))

def read_index(path: Path) -> List[str]:
    """读取索引 txt，忽略空行。"""; return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []

def index_images(dataset_dir: Path, index_name: str = "val.txt") -> Tuple[List[Path], bool]:
    """解析索引行：绝对路径失效时回退 images/<basename>，返回 (图片路径, 是否需临时 yaml)。"""; images_dir, paths, needs_temp = dataset_dir / "images", [], False
    for line in read_index(dataset_dir / index_name):
        p = Path(line)
        if not p.exists():
            p = images_dir / line.replace("\\", "/").rsplit("/", 1)[-1]
            if not p.exists(): continue
            needs_temp = True
        paths.append(p)
    return paths, needs_temp

def pick_image(dataset_dir: Path) -> Optional[Path]:
    """从 val.txt 或 images 目录挑首张有效图片。"""; paths, _ = index_images(dataset_dir); images_dir = dataset_dir / "images"
    if paths: return paths[0]
    return next((p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS), None) if images_dir.exists() else None

def resolve_weight(explicit: Optional[str], candidates: Sequence[Path]) -> Path:
    """显式权重优先，否则首个存在候选，最后回退候选首位。"""; return Path(explicit) if explicit else next((p for p in candidates if p.exists()), candidates[0])

def load_model(weight: Path) -> Any:
    """加载 ultralytics YOLO 模型。"""; from ultralytics import YOLO; return YOLO(str(weight))

def cls_name(names: Any, cls_id: int) -> str:
    """类别 ID -> 类别名（兼容 dict / list 两种 names）。"""
    if isinstance(names, dict): return str(names.get(cls_id, names.get(str(cls_id), cls_id)))
    return str(names[cls_id]) if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names) else str(cls_id)

def normalize_names(raw_names: Any) -> Dict[int, str]:
    """把 data.yaml 的 names 归一化为 {int: str}。"""
    if isinstance(raw_names, list): return {i: str(v) for i, v in enumerate(raw_names)}
    return {int(k): str(v) for k, v in raw_names.items()} if isinstance(raw_names, dict) else {}

def label_class_ids(labels_dir: Path, img_p: Path) -> List[int]:
    """读取单张图片标注的类别 ID 列表。"""; lbl, ids = labels_dir / f"{img_p.stem}.txt", []
    if lbl.exists():
        for line in lbl.read_text(encoding="utf-8").splitlines():
            try: ids.append(int(line.split()[0]))
            except (ValueError, IndexError): pass
    return ids

def count_labels(labels_dir: Path, img_paths: Iterable[Path]) -> Counter:
    """统计多张图片标注中的各类别真实目标数。"""; counts: Counter = Counter()
    for p in img_paths: counts.update(label_class_ids(labels_dir, p))
    return counts

def print_metrics(metrics: Any) -> None:
    """打印整体 Precision / Recall / mAP 与推理延迟。"""; box = metrics.box
    print(f"\n【一、整体评估指标 (Overall Metrics)】\n  - Precision (精准率): {box.mp:.4f}\n  - Recall    (召回率): {box.mr:.4f}\n  - mAP@0.5:            {box.map50:.4f}\n  - mAP@0.5:0.95:       {box.map:.4f}")
    if hasattr(metrics, "speed") and "inference" in metrics.speed: print(f"  - 推理延迟:           {metrics.speed['inference']:.2f} ms / 图像\n")

def print_class_table(box: Any, names: Any, gt_counts: Counter) -> None:
    """打印各类别 Precision / Recall / mAP 明细表。"""
    print(f"【二、各类别详细指标 (Per-Class Performance)】\n {'ID':<3} | {'类别名称 (Class)':<15} | {'真实数':<6} | {'Precision':<9} | {'Recall':<9} | {'mAP50':<9} | {'mAP50-95':<9}\n" + "-" * 75)
    for i, cid in enumerate(int(c) for c in box.ap_class_index):
        p, r = (box.p[i] if i < len(box.p) else 0.0), (box.r[i] if i < len(box.r) else 0.0); m50, m = (box.ap50[i] if i < len(box.ap50) else 0.0), (box.ap[i] if i < len(box.ap) else 0.0)
        print(f" {cid:<3} | {cls_name(names, cid):<15} | {gt_counts.get(cid, 0):<6} | {p:<9.4f} | {r:<9.4f} | {m50:<9.4f} | {m:<9.4f}")
