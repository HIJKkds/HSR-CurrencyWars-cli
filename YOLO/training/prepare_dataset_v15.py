# -*- coding: utf-8 -*-
"""
A:/YOLO/training/prepare_dataset_v15.py - YOLOv11 15类真值数据集准备、分组去重校验与离线 Copy-Paste 扩增工具

核心职责（对应 P0-1 / BUG-YOLO-01 + §3.1.1）：
1. 从 `cloud_package_yolo11s_15cls_v3/my_dataset.zip` 解压/校验唯一 15 类真值集至 `YOLO/my_dataset_v15/`，
   生成与 `autochess/core/perception/_recognizer/yolo_runtime.py::CLASS_NAMES` 逐字一致的标准 `data.yaml`；
2. 自动检测并补齐缺失的空 `.txt` 标签文件（纯背景负样本显式落盘，消除 Ultralytics missing label 警告）；
3. 支持按「采集场次 / 对局前缀 + 时间间隔聚类」分组划分 train/val + MD5 去重校验，输出每类框数统计报告；
4. 内置离线前景 Copy-Paste 合成扩增（针对 `btn_refresh`, `num_pop`, `drop_mineral`, `num_hp`,
   `btn_auto_battle`, `slot_special_shop` 等长尾类，支持 `--target-min-boxes 400` 与 `--tail-classes`），仅写入独立增强目录，严禁污染原始标注！
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import yaml

_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))

from training.trainer_common import DEFAULT_YOLO_CLASS_NAMES
from utils.image_io import imread_unicode, imwrite_unicode

IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
DEFAULT_ZIP_PATH = _YOLO_ROOT / "cloud_package_yolo11s_15cls_v3" / "my_dataset.zip"
DEFAULT_DATASET_V15_DIR = _YOLO_ROOT / "my_dataset_v15"
DEFAULT_AUG_OUTPUT_DIR = _YOLO_ROOT / "my_dataset_v15_aug"
DEFAULT_TAIL_CLASSES: Tuple[int, ...] = (
    1,   # btn_refresh
    4,   # num_pop
    9,   # drop_mineral
    10,  # num_hp
    13,  # btn_auto_battle
    14,  # slot_special_shop
)

_SNAPSHOT_TS_RE = re.compile(r"^snapshot_(\d{8})_(\d{6})")
_NAMED_PREFIX_RE = re.compile(r"^((?:match|session|game|round|episode)_[A-Za-z0-9-]+?)(?:_|$)", re.IGNORECASE)
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


def build_v15_data_yaml_dict(dataset_dir: Path) -> Dict[str, Any]:
    """构建标准 15 类 data.yaml 字典，类别顺序严格对齐 CLASS_NAMES。"""
    return {
        "path": str(dataset_dir.resolve()).replace("\\", "/"),
        "train": "train.txt",
        "val": "val.txt",
        "nc": len(DEFAULT_YOLO_CLASS_NAMES),
        "names": {int(k): str(v) for k, v in sorted(DEFAULT_YOLO_CLASS_NAMES.items())},
    }


def write_v15_data_yaml(dataset_dir: Path) -> Path:
    """原子写出标准 15 类 data.yaml。"""
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = dataset_dir / "data.yaml"
    cfg = build_v15_data_yaml_dict(dataset_dir)
    header = (
        "# 唯一 15 类真值数据集 (对齐 autochess/core/perception/_recognizer/yolo_runtime.py::CLASS_NAMES)\n"
    )
    content = header + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
    tmp_path = yaml_path.with_suffix(".yaml.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(str(tmp_path), str(yaml_path))

    classes_txt = dataset_dir / "classes.txt"
    classes_content = "\n".join(DEFAULT_YOLO_CLASS_NAMES[i] for i in sorted(DEFAULT_YOLO_CLASS_NAMES)) + "\n"
    tmp_cls = classes_txt.with_suffix(".txt.tmp")
    tmp_cls.write_text(classes_content, encoding="utf-8")
    os.replace(str(tmp_cls), str(classes_txt))
    return yaml_path


def ensure_v15_extracted(
    zip_path: Path = DEFAULT_ZIP_PATH,
    dataset_dir: Path = DEFAULT_DATASET_V15_DIR,
    force: bool = False,
) -> Dict[str, Any]:
    """若目标数据集缺少 images/ 或 force=True，则从 v3 压缩包解压并写入标准 15 类 data.yaml。"""
    zip_path = Path(zip_path)
    dataset_dir = Path(dataset_dir)
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"

    existing_imgs = (
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if images_dir.is_dir()
        else []
    )
    extracted = False
    if force or len(existing_imgs) == 0:
        if not zip_path.is_file():
            raise FileNotFoundError(f"未找到 15 类真值集压缩包: {zip_path}")
        dataset_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dataset_dir)
        extracted = True

    yaml_path = write_v15_data_yaml(dataset_dir)
    img_count = len([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]) if images_dir.is_dir() else 0
    lbl_count = len(list(labels_dir.glob("*.txt"))) if labels_dir.is_dir() else 0
    return {
        "extracted": extracted,
        "dataset_dir": str(dataset_dir),
        "data_yaml": str(yaml_path),
        "images": img_count,
        "labels": lbl_count,
    }


def list_dataset_images(dataset_dir: Path) -> List[Path]:
    images_dir = Path(dataset_dir) / "images"
    if not images_dir.is_dir():
        return []
    return sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def fill_missing_empty_labels(dataset_dir: Path, dry_run: bool = False) -> Dict[str, Any]:
    """扫描 images/ 并为缺失的标注文件补齐空 .txt（纯背景负样本）。"""
    dataset_dir = Path(dataset_dir)
    labels_dir = dataset_dir / "labels"
    if not dry_run:
        labels_dir.mkdir(parents=True, exist_ok=True)

    images = list_dataset_images(dataset_dir)
    missing_stems: List[str] = []
    created_files: List[str] = []

    for img_p in images:
        lbl_p = labels_dir / f"{img_p.stem}.txt"
        if not lbl_p.is_file():
            missing_stems.append(img_p.stem)
            if not dry_run:
                lbl_p.write_text("", encoding="utf-8")
                created_files.append(lbl_p.name)

    return {
        "total_images": len(images),
        "missing_before": len(missing_stems),
        "missing_stems": missing_stems,
        "created_count": len(created_files),
        "dry_run": dry_run,
    }


def compute_file_md5(file_path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_session_prefix(filename_or_path: str | Path) -> str:
    """从文件名提取采集场次 / 对局前缀。"""
    stem = Path(filename_or_path).stem
    m_named = _NAMED_PREFIX_RE.match(stem)
    if m_named:
        return m_named.group(1).lower()
    m_snap = _SNAPSHOT_TS_RE.match(stem)
    if m_snap:
        ymd, hms = m_snap.groups()
        return f"snapshot_{ymd}_{hms[:2]}"
    if _UUID_RE.match(stem):
        return f"uuid_{stem}"
    if "_" in stem:
        return stem.split("_", 1)[0].lower()
    return f"file_{stem}"


def _parse_snapshot_dt(stem: str) -> Optional[_dt.datetime]:
    m = _SNAPSHOT_TS_RE.match(stem)
    if not m:
        return None
    try:
        return _dt.datetime.strptime(f"{m.group(1)}_{m.group(2)}", "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def group_images_by_session(
    image_paths: Sequence[Path],
    time_gap_minutes: float = 20.0,
) -> Dict[str, List[Path]]:
    """按采集场次/对局前缀分组；对 `snapshot_YYYYMMDD_HHMMSS` 按时间间隔聚类成连续对局场次。"""
    groups: Dict[str, List[Path]] = defaultdict(list)
    snapshots: List[Tuple[_dt.datetime, Path]] = []

    for img_p in sorted(image_paths, key=lambda p: p.name):
        dt = _parse_snapshot_dt(img_p.stem)
        if dt is not None:
            snapshots.append((dt, img_p))
        else:
            groups[extract_session_prefix(img_p)].append(img_p)

    if snapshots:
        snapshots.sort(key=lambda item: item[0])
        gap_td = _dt.timedelta(minutes=max(1.0, float(time_gap_minutes)))
        session_idx = 0
        prev_dt: Optional[_dt.datetime] = None
        current_key = ""
        for dt, img_p in snapshots:
            if prev_dt is None or (dt - prev_dt) > gap_td:
                session_idx += 1
                current_key = f"session_{session_idx:03d}_{dt.strftime('%Y%m%d_%H%M')}"
            groups[current_key].append(img_p)
            prev_dt = dt

    return dict(sorted(groups.items(), key=lambda kv: kv[0]))


def _parse_label_file(lbl_path: Path, nc: Optional[int] = None) -> List[Tuple[int, float, float, float, float]]:
    if not lbl_path.is_file():
        return []
    boxes: List[Tuple[int, float, float, float, float]] = []
    for raw in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        toks = raw.strip().split()
        if len(toks) != 5:
            continue
        try:
            cid = int(float(toks[0]))
            xc, yc, w, h = (float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4]))
        except ValueError:
            continue
        if cid < 0 or (nc is not None and cid >= nc):
            continue
        boxes.append((cid, xc, yc, w, h))
    return boxes


def _resolve_split_entries(dataset_dir: Path, split_name: str) -> List[Path]:
    txt_p = dataset_dir / f"{split_name}.txt"
    if not txt_p.is_file():
        return []
    images_dir = dataset_dir / "images"
    out: List[Path] = []
    for raw in txt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        cand = Path(line)
        if cand.is_file():
            out.append(cand)
            continue
        fb = images_dir / line.replace("\\", "/").rsplit("/", 1)[-1]
        if fb.is_file():
            out.append(fb)
        else:
            out.append(dataset_dir / line)
    return out


def _sort_paths_chronologically(paths: Sequence[Path]) -> List[Path]:
    return sorted(
        paths,
        key=lambda p: (_parse_snapshot_dt(p.stem) or _dt.datetime.max, p.name),
    )


def _split_group_into_temporal_windows(
    group_name: str,
    group_paths: Sequence[Path],
    max_window_size: int,
) -> List[Tuple[str, List[Path]]]:
    """将超大场次按时间/文件名顺序切分为连续子窗口，兼顾局部时序连续性与比例可控性。"""
    n = len(group_paths)
    win_cap = max(1, int(max_window_size))
    if n <= win_cap:
        return [(group_name, list(group_paths))]

    ordered = _sort_paths_chronologically(group_paths)
    n_chunks = max(2, math.ceil(n / float(win_cap)))
    base_sz, rem = divmod(n, n_chunks)
    windows: List[Tuple[str, List[Path]]] = []
    pos = 0
    for idx in range(n_chunks):
        sz = base_sz + (1 if idx < rem else 0)
        chunk = ordered[pos : pos + sz]
        pos += sz
        if chunk:
            windows.append((f"{group_name}__w{idx + 1:02d}", chunk))
    return windows


def _bisect_unit_on_class(
    unit_name: str,
    unit_paths: Sequence[Path],
    labels_dir: Path,
    target_cid: int,
) -> Optional[List[Tuple[str, List[Path]]]]:
    """若单一单元垄断某类别的 >=2 张样本，沿时间中位切分使其分别落入两侧。"""
    if len(unit_paths) < 2:
        return None
    ordered = _sort_paths_chronologically(unit_paths)
    occ_indices: List[int] = []
    for idx, ip in enumerate(ordered):
        boxes = _parse_label_file(labels_dir / f"{ip.stem}.txt")
        if any(cid == target_cid for cid, *_ in boxes):
            occ_indices.append(idx)
    if len(occ_indices) < 2:
        return None
    k = len(occ_indices) // 2
    split_at = (occ_indices[k - 1] + occ_indices[k]) // 2 + 1
    split_at = max(1, min(len(ordered) - 1, split_at))
    left = ordered[:split_at]
    right = ordered[split_at:]
    if not left or not right:
        return None
    return [(f"{unit_name}__a", left), (f"{unit_name}__b", right)]


def _compute_unit_class_stats(
    units: Sequence[Tuple[str, List[Path]]],
    labels_dir: Path,
) -> Tuple[Dict[str, Counter], Dict[str, Counter], Counter, Counter]:
    unit_cls_boxes: Dict[str, Counter] = {}
    unit_cls_imgs: Dict[str, Counter] = {}
    total_cls_boxes: Counter = Counter()
    total_cls_imgs: Counter = Counter()
    for uname, upaths in units:
        c_boxes: Counter = Counter()
        c_imgs: Counter = Counter()
        for ip in upaths:
            boxes = _parse_label_file(labels_dir / f"{ip.stem}.txt")
            if not boxes:
                continue
            seen_cids: Set[int] = set()
            for cid, *_ in boxes:
                c_boxes[cid] += 1
                total_cls_boxes[cid] += 1
                seen_cids.add(cid)
            for cid in seen_cids:
                c_imgs[cid] += 1
                total_cls_imgs[cid] += 1
        unit_cls_boxes[uname] = c_boxes
        unit_cls_imgs[uname] = c_imgs
    return unit_cls_boxes, unit_cls_imgs, total_cls_boxes, total_cls_imgs


def _select_val_units(
    units: Sequence[Tuple[str, List[Path]]],
    *,
    unit_cls_boxes: Mapping[str, Counter],
    unit_cls_imgs: Mapping[str, Counter],
    total_cls_boxes: Counter,
    total_cls_imgs: Counter,
    coverable_classes: Set[int],
    total_unique: int,
    target_val: int,
    min_val: int,
    max_val: int,
    max_unit_for_val: int,
    val_ratio: float,
    seed: int,
    enforce_train_survival: bool = True,
) -> Dict[str, Any]:
    """从候选单元中挑选验证集，满足规模上限、比例逼近与类别双向覆盖。"""
    remaining = list(units)
    rng = random.Random(seed)
    rng.shuffle(remaining)

    val_imgs: List[Path] = []
    train_imgs: List[Path] = []
    val_groups: List[str] = []
    train_groups: List[str] = []
    val_cls_boxes: Counter = Counter()
    val_cls_imgs: Counter = Counter()

    while remaining and len(val_imgs) < max_val and len(remaining) > 1:
        missing_in_val = {c for c in coverable_classes if val_cls_imgs[c] == 0}
        need_more_size = len(val_imgs) < min_val
        if not need_more_size and not missing_in_val and len(val_imgs) >= target_val:
            break

        best_idx: Optional[int] = None
        best_score = -1e18
        dist_before = abs(len(val_imgs) - target_val)

        for idx, (uname, upaths) in enumerate(remaining):
            u_len = len(upaths)
            if u_len <= 0 or u_len > max_unit_for_val:
                continue
            if len(val_imgs) + u_len > max_val or len(val_imgs) + u_len > total_unique - 1:
                continue

            u_imgs = unit_cls_imgs[uname]
            if enforce_train_survival:
                drains_train = any(
                    val_cls_imgs[c] + u_imgs[c] >= total_cls_imgs[c]
                    for c in coverable_classes
                    if u_imgs[c] > 0
                )
                if drains_train:
                    continue

            u_boxes = unit_cls_boxes[uname]
            newly_covered = sum(1 for c in missing_in_val if u_imgs[c] > 0)
            dist_after = abs((len(val_imgs) + u_len) - target_val)
            if not need_more_size and not missing_in_val and dist_after >= dist_before:
                continue

            dist_gain = (dist_before - dist_after) / max(1.0, float(target_val))
            scarcity_gain = sum(1.0 / (1.0 + val_cls_boxes[c]) for c, cnt in u_boxes.items() if cnt > 0)
            hoard_penalty = 0.0
            share_limit = max(0.60, val_ratio + 0.35)
            for c, cnt in u_boxes.items():
                if cnt > 0 and total_cls_boxes[c] >= 4:
                    new_share = (val_cls_boxes[c] + cnt) / float(total_cls_boxes[c])
                    if new_share > share_limit:
                        hoard_penalty += (new_share - share_limit) * 2.0

            score = newly_covered * 100.0 + dist_gain * 5.0 + scarcity_gain * 0.25 - hoard_penalty
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            break

        uname, upaths = remaining.pop(best_idx)
        val_groups.append(uname)
        val_imgs.extend(upaths)
        val_cls_boxes.update(unit_cls_boxes[uname])
        val_cls_imgs.update(unit_cls_imgs[uname])

    train_cls_imgs: Counter = Counter()
    for uname, upaths in remaining:
        train_groups.append(uname)
        train_imgs.extend(upaths)
        train_cls_imgs.update(unit_cls_imgs[uname])

    size_ok = (min_val <= len(val_imgs) <= max_val)
    missing_val_cls = sorted(c for c in coverable_classes if val_cls_imgs[c] == 0)
    missing_train_cls = sorted(c for c in coverable_classes if train_cls_imgs[c] == 0)
    cov_ok = (len(missing_val_cls) == 0 and len(missing_train_cls) == 0)

    return {
        "train_imgs": train_imgs,
        "val_imgs": val_imgs,
        "train_groups": train_groups,
        "val_groups": val_groups,
        "val_cls_imgs": val_cls_imgs,
        "train_cls_imgs": train_cls_imgs,
        "size_ok": size_ok,
        "cov_ok": cov_ok,
        "missing_val_cls": missing_val_cls,
        "missing_train_cls": missing_train_cls,
    }


def deduplicate_and_resplit(
    dataset_dir: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    time_gap_minutes: float = 20.0,
    dry_run: bool = False,
    max_val_ratio_tolerance: float = 0.05,
    oversized_group_factor: float = 1.25,
) -> Dict[str, Any]:
    """MD5 去重 + 按采集场次/对局分组划分 train/val（大场次防失衡 + 零 MD5 泄漏 + 全类覆盖）。"""
    dataset_dir = Path(dataset_dir)
    all_imgs = list_dataset_images(dataset_dir)
    md5_map: Dict[str, List[Path]] = defaultdict(list)
    for p in all_imgs:
        md5_map[compute_file_md5(p)].append(p)

    unique_imgs: List[Path] = []
    duplicate_groups: List[List[str]] = []
    for _digest, paths in sorted(md5_map.items(), key=lambda kv: kv[1][0].name):
        paths_sorted = sorted(paths, key=lambda p: p.name)
        unique_imgs.append(paths_sorted[0])
        if len(paths_sorted) > 1:
            duplicate_groups.append([p.name for p in paths_sorted])

    session_groups = group_images_by_session(unique_imgs, time_gap_minutes=time_gap_minutes)
    total_unique = len(unique_imgs)
    labels_dir = dataset_dir / "labels"

    eff_val_ratio = max(0.0, min(0.95, float(val_ratio)))
    if total_unique <= 1 or eff_val_ratio == 0.0:
        train_imgs = sorted(unique_imgs, key=lambda p: p.name)
        val_imgs: List[Path] = []
        train_groups = sorted(session_groups.keys())
        val_groups: List[str] = []
        split_strategy = "trivial"
        split_unit_count = len(session_groups)
    else:
        target_val = max(1, min(total_unique - 1, int(round(total_unique * eff_val_ratio))))
        tol_ratio = max(0.0, float(max_val_ratio_tolerance))
        if total_unique >= 20:
            tol_frames = max(1, int(math.floor(total_unique * tol_ratio)))
            min_val = max(1, target_val - tol_frames)
            max_val = min(total_unique - 1, target_val + tol_frames)
        else:
            min_val = 1
            max_val = min(
                total_unique - 1,
                max(target_val, int(round(total_unique * (eff_val_ratio + tol_ratio)))),
            )
        max_val = max(target_val, min(total_unique - 1, max_val))
        min_val = min(min_val, target_val)
        oversized_limit = max(1, int(math.floor(target_val * max(1.0, float(oversized_group_factor)))))

        intact_units = list(session_groups.items())
        u_boxes, u_imgs, tot_boxes, tot_imgs = _compute_unit_class_stats(intact_units, labels_dir)
        coverable_classes = {cid for cid, cnt in tot_imgs.items() if cnt >= 2}

        # 阶段 1：优先保持采集场次完整不切分（严禁将 > target_val * 1.25 的超大场次整块塞入 val）
        best_res = _select_val_units(
            intact_units,
            unit_cls_boxes=u_boxes,
            unit_cls_imgs=u_imgs,
            total_cls_boxes=tot_boxes,
            total_cls_imgs=tot_imgs,
            coverable_classes=coverable_classes,
            total_unique=total_unique,
            target_val=target_val,
            min_val=min_val,
            max_val=max_val,
            max_unit_for_val=oversized_limit,
            val_ratio=eff_val_ratio,
            seed=seed,
            enforce_train_survival=True,
        )
        split_strategy = "intact_groups"
        current_units = intact_units

        # 阶段 2：若完整场次无法同时满足目标验证比例容差与全类双向覆盖，则对超大场次按时间子窗口切分
        if not (best_res["size_ok"] and best_res["cov_ok"]):
            split_strategy = "temporal_subwindows"
            win_cap = max(4, min(oversized_limit, max(6, target_val // 3)))
            current_units = []
            for gname, gpaths in intact_units:
                if len(gpaths) > win_cap:
                    current_units.extend(_split_group_into_temporal_windows(gname, gpaths, win_cap))
                else:
                    current_units.append((gname, list(gpaths)))

            u_boxes, u_imgs, tot_boxes, tot_imgs = _compute_unit_class_stats(current_units, labels_dir)
            best_res = _select_val_units(
                current_units,
                unit_cls_boxes=u_boxes,
                unit_cls_imgs=u_imgs,
                total_cls_boxes=tot_boxes,
                total_cls_imgs=tot_imgs,
                coverable_classes=coverable_classes,
                total_unique=total_unique,
                target_val=target_val,
                min_val=min_val,
                max_val=max_val,
                max_unit_for_val=max(win_cap, oversized_limit),
                val_ratio=eff_val_ratio,
                seed=seed,
                enforce_train_survival=True,
            )

            # 针对仍被单一子窗口垄断的稀缺类或未达下限的比例做定点细粒度时间二分
            max_refine = max(6, len(coverable_classes) + 4)
            for _ in range(max_refine):
                if best_res["size_ok"] and best_res["cov_ok"]:
                    break
                changed = False
                if not best_res["cov_ok"]:
                    bad_cids = best_res["missing_val_cls"] + [
                        c for c in best_res["missing_train_cls"] if c not in best_res["missing_val_cls"]
                    ]
                    for cid in bad_cids:
                        # 优先二分自身拥有 >=2 张含该类样本的单元
                        mono_cands = [
                            (uname, upaths)
                            for uname, upaths in current_units
                            if u_imgs[uname][cid] >= 2 and len(upaths) >= 2
                        ]
                        mono_cands.sort(key=lambda item: (u_imgs[item[0]][cid], len(item[1])), reverse=True)
                        for uname, upaths in mono_cands:
                            bisected = _bisect_unit_on_class(uname, upaths, labels_dir, cid)
                            if bisected is not None:
                                idx_pos = next(i for i, it in enumerate(current_units) if it[0] == uname)
                                current_units = current_units[:idx_pos] + bisected + current_units[idx_pos + 1 :]
                                changed = True
                                break
                        if changed:
                            break
                if not changed and (not best_res["size_ok"] or not best_res["cov_ok"]):
                    # 找不到垄断二分点时，细化最大非单帧单元以提供更小粒度凑整
                    splittable = [item for item in current_units if len(item[1]) > 2]
                    if splittable:
                        splittable.sort(key=lambda item: len(item[1]), reverse=True)
                        uname, upaths = splittable[0]
                        sub_cap = max(2, len(upaths) // 2)
                        sub_wins = _split_group_into_temporal_windows(uname, upaths, sub_cap)
                        if len(sub_wins) > 1:
                            idx_pos = next(i for i, it in enumerate(current_units) if it[0] == uname)
                            current_units = current_units[:idx_pos] + sub_wins + current_units[idx_pos + 1 :]
                            changed = True
                if not changed:
                    break
                u_boxes, u_imgs, tot_boxes, tot_imgs = _compute_unit_class_stats(current_units, labels_dir)
                best_res = _select_val_units(
                    current_units,
                    unit_cls_boxes=u_boxes,
                    unit_cls_imgs=u_imgs,
                    total_cls_boxes=tot_boxes,
                    total_cls_imgs=tot_imgs,
                    coverable_classes=coverable_classes,
                    total_unique=total_unique,
                    target_val=target_val,
                    min_val=min_val,
                    max_val=max_val,
                    max_unit_for_val=max_val,
                    val_ratio=eff_val_ratio,
                    seed=seed,
                    enforce_train_survival=True,
                )

            if len(best_res["val_imgs"]) == 0:
                best_res = _select_val_units(
                    current_units,
                    unit_cls_boxes=u_boxes,
                    unit_cls_imgs=u_imgs,
                    total_cls_boxes=tot_boxes,
                    total_cls_imgs=tot_imgs,
                    coverable_classes=coverable_classes,
                    total_unique=total_unique,
                    target_val=target_val,
                    min_val=min_val,
                    max_val=max_val,
                    max_unit_for_val=max_val,
                    val_ratio=eff_val_ratio,
                    seed=seed,
                    enforce_train_survival=False,
                )

        train_imgs = sorted(best_res["train_imgs"], key=lambda p: p.name)
        val_imgs = sorted(best_res["val_imgs"], key=lambda p: p.name)
        train_groups = best_res["train_groups"]
        val_groups = best_res["val_groups"]
        split_unit_count = len(current_units)

    if not dry_run:
        train_lines = [f"images/{p.name}" for p in train_imgs]
        val_lines = [f"images/{p.name}" for p in val_imgs]
        (dataset_dir / "train.txt").write_text("\n".join(train_lines) + ("\n" if train_lines else ""), encoding="utf-8")
        (dataset_dir / "val.txt").write_text("\n".join(val_lines) + ("\n" if val_lines else ""), encoding="utf-8")

    return {
        "total_images_on_disk": len(all_imgs),
        "unique_md5_images": total_unique,
        "duplicate_md5_groups": duplicate_groups,
        "duplicate_images_skipped": len(all_imgs) - total_unique,
        "session_group_count": len(session_groups),
        "split_unit_count": split_unit_count,
        "split_strategy": split_strategy,
        "train_count": len(train_imgs),
        "val_count": len(val_imgs),
        "val_ratio_actual": round(len(val_imgs) / max(1, total_unique), 4),
        "train_groups": sorted(train_groups),
        "val_groups": sorted(val_groups),
        "dry_run": dry_run,
    }


def collect_dataset_stats(
    dataset_dir: Path,
    nc: int = 15,
    class_names: Mapping[int, str] = DEFAULT_YOLO_CLASS_NAMES,
    target_min_boxes: int = 400,
    check_md5_overlap: bool = True,
) -> Dict[str, Any]:
    """只读采集数据集全量统计：图像数、缺失标签、空白负样本、train/val 每类框数与去重检查。"""
    dataset_dir = Path(dataset_dir)
    labels_dir = dataset_dir / "labels"
    all_imgs = list_dataset_images(dataset_dir)

    train_imgs = _resolve_split_entries(dataset_dir, "train")
    val_imgs = _resolve_split_entries(dataset_dir, "val")

    split_map: Dict[str, str] = {}
    for p in train_imgs:
        split_map[p.name] = "train"
    for p in val_imgs:
        split_map[p.name] = "val" if p.name not in split_map else "overlap"

    missing_labels: List[str] = []
    empty_labels = 0
    total_counts: Counter = Counter()
    train_counts: Counter = Counter()
    val_counts: Counter = Counter()
    total_boxes = 0

    for img_p in all_imgs:
        lbl_p = labels_dir / f"{img_p.stem}.txt"
        if not lbl_p.is_file():
            missing_labels.append(img_p.name)
            continue
        boxes = _parse_label_file(lbl_p, nc=nc)
        if not boxes:
            empty_labels += 1
            continue
        sp = split_map.get(img_p.name, "unassigned")
        for cid, *_ in boxes:
            total_counts[cid] += 1
            total_boxes += 1
            if sp == "train":
                train_counts[cid] += 1
            elif sp == "val":
                val_counts[cid] += 1

    md5_duplicates = 0
    cross_split_md5_leaks = 0
    if check_md5_overlap and all_imgs:
        md5_to_splits: Dict[str, Set[str]] = defaultdict(set)
        md5_counts: Counter = Counter()
        for img_p in all_imgs:
            d = compute_file_md5(img_p)
            md5_counts[d] += 1
            md5_to_splits[d].add(split_map.get(img_p.name, "unassigned"))
        md5_duplicates = sum(cnt - 1 for cnt in md5_counts.values() if cnt > 1)
        cross_split_md5_leaks = sum(1 for s in md5_to_splits.values() if "train" in s and "val" in s)

    per_class: List[Dict[str, Any]] = []
    tail_classes: List[Dict[str, Any]] = []
    for cid in range(nc):
        cname = str(class_names.get(cid, f"class_{cid}"))
        tot = int(total_counts.get(cid, 0))
        tr = int(train_counts.get(cid, 0))
        va = int(val_counts.get(cid, 0))
        row = {
            "class_id": cid,
            "class_name": cname,
            "train_boxes": tr,
            "val_boxes": va,
            "total_boxes": tot,
        }
        per_class.append(row)
        if tot < target_min_boxes:
            tail_classes.append(row)

    n_imgs = len(all_imgs)
    return {
        "dataset_dir": str(dataset_dir),
        "num_classes": nc,
        "total_images": n_imgs,
        "train_images": len(train_imgs),
        "val_images": len(val_imgs),
        "missing_labels_count": len(missing_labels),
        "missing_labels": missing_labels,
        "empty_labels_count": empty_labels,
        "background_ratio": round(empty_labels / max(1, n_imgs), 4),
        "total_boxes": total_boxes,
        "md5_duplicates": md5_duplicates,
        "cross_split_md5_leaks": cross_split_md5_leaks,
        "target_min_boxes": target_min_boxes,
        "tail_classes": tail_classes,
        "per_class": per_class,
    }


def _box_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-9, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-9, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _xywh_to_xyxy(xc: float, yc: float, w: float, h: float) -> Tuple[float, float, float, float]:
    return (xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5)


def copy_paste_augment_long_tail(
    dataset_dir: Path,
    output_dir: Path,
    *,
    target_min_boxes: int = 400,
    tail_classes: Optional[Sequence[int]] = DEFAULT_TAIL_CLASSES,
    seed: int = 42,
    max_pastes_per_image: int = 6,
    max_synth_images: int = 400,
    copy_base_dataset: bool = True,
) -> Dict[str, Any]:
    """
    离线前景 Copy-Paste 合成扩增（仅从训练集采样前景贴图，写入独立增强目录，严禁污染原始标注）。
    注意：严禁水平/垂直翻转，保留棋盘与 HUD 空间方位语义。
    """
    src_dir = Path(dataset_dir).resolve()
    dst_dir = Path(output_dir).resolve()
    if src_dir == dst_dir:
        raise ValueError(f"安全拦截：增强输出目录不得与源数据集相同 ({dst_dir})，防止污染原始标注！")

    dst_images = dst_dir / "images"
    dst_labels = dst_dir / "labels"
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    train_imgs = _resolve_split_entries(src_dir, "train")
    val_imgs = _resolve_split_entries(src_dir, "val")
    if not train_imgs:
        train_imgs = list_dataset_images(src_dir)

    src_labels = src_dir / "labels"
    rng = random.Random(seed)

    # 1. 若开启 copy_base_dataset，则将原图与原始标签完整复制至独立增强目录（val.txt 保持纯净零增强）
    copied_train_names: List[str] = []
    copied_val_names: List[str] = []
    if copy_base_dataset:
        for split_imgs, bucket in ((train_imgs, copied_train_names), (val_imgs, copied_val_names)):
            for img_p in split_imgs:
                if not img_p.is_file():
                    continue
                shutil.copy2(img_p, dst_images / img_p.name)
                lbl_p = src_labels / f"{img_p.stem}.txt"
                dst_lbl = dst_labels / f"{img_p.stem}.txt"
                if lbl_p.is_file():
                    shutil.copy2(lbl_p, dst_lbl)
                else:
                    dst_lbl.write_text("", encoding="utf-8")
                bucket.append(f"images/{img_p.name}")

    # 2. 仅从 train split 收集长尾类前景切片与现有训练集类别框数
    train_class_counts: Counter = Counter()
    patch_bank: Dict[int, List[Tuple[np.ndarray, float, float]]] = defaultdict(list)
    train_records: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []

    target_set: Optional[Set[int]] = set(int(c) for c in tail_classes) if tail_classes is not None else None

    for img_p in train_imgs:
        if not img_p.is_file():
            continue
        boxes = _parse_label_file(src_labels / f"{img_p.stem}.txt", nc=len(DEFAULT_YOLO_CLASS_NAMES))
        train_records.append((img_p, boxes))
        for cid, *_ in boxes:
            train_class_counts[cid] += 1

    # 决定需要扩增的目标类别（训练集框数 < target_min_boxes）
    needed_counts: Dict[int, int] = {}
    candidate_cids = sorted(target_set) if target_set is not None else sorted(DEFAULT_YOLO_CLASS_NAMES.keys())
    for cid in candidate_cids:
        cur = int(train_class_counts.get(cid, 0))
        if cur < target_min_boxes:
            needed_counts[cid] = target_min_boxes - cur

    if needed_counts:
        for img_p, boxes in train_records:
            relevant = [b for b in boxes if b[0] in needed_counts]
            if not relevant:
                continue
            mat = imread_unicode(img_p)
            if mat is None or mat.size == 0:
                continue
            ih, iw = mat.shape[:2]
            for cid, xc, yc, bw, bh in relevant:
                x1 = max(0, int(round((xc - bw * 0.5) * iw)))
                y1 = max(0, int(round((yc - bh * 0.5) * ih)))
                x2 = min(iw, int(round((xc + bw * 0.5) * iw)))
                y2 = min(ih, int(round((yc + bh * 0.5) * ih)))
                if x2 - x1 < 6 or y2 - y1 < 6:
                    continue
                crop = mat[y1:y2, x1:x2].copy()
                patch_bank[cid].append((crop, bw, bh))

    # 3. 合成新样本并写入独立增强目录
    added_per_class: Counter = Counter()
    synth_train_names: List[str] = []
    synth_idx = 0

    # 优先选有背景图或任意训练图作为底板
    bg_candidates = [rec for rec in train_records if rec[0].is_file()]
    active_cids = [cid for cid, deficit in needed_counts.items() if deficit > 0 and patch_bank.get(cid)]

    while active_cids and synth_idx < max_synth_images and bg_candidates:
        base_img_p, base_boxes = rng.choice(bg_candidates)
        canvas = imread_unicode(base_img_p)
        if canvas is None or canvas.size == 0:
            continue
        ch, cw = canvas.shape[:2]
        canvas = canvas.copy()
        new_boxes = list(base_boxes)
        occupied_xyxy = [_xywh_to_xyxy(xc, yc, w, h) for _, xc, yc, w, h in new_boxes]

        pastes_here = 0
        for _ in range(max_pastes_per_image * 2):
            if pastes_here >= max_pastes_per_image or not active_cids:
                break
            cid = rng.choice(active_cids)
            crop, orig_w, orig_h = rng.choice(patch_bank[cid])
            scale_j = rng.uniform(0.90, 1.10)
            pw = max(6, min(int(cw * 0.45), int(round(crop.shape[1] * scale_j))))
            ph = max(6, min(int(ch * 0.45), int(round(crop.shape[0] * scale_j))))
            if pw >= cw - 4 or ph >= ch - 4:
                continue

            placed = False
            for _attempt in range(12):
                px1 = rng.randint(2, cw - pw - 2)
                py1 = rng.randint(2, ch - ph - 2)
                px2 = px1 + pw
                py2 = py1 + ph
                cand_norm = (px1 / cw, py1 / ch, px2 / cw, py2 / ch)
                if all(_box_iou_xyxy(cand_norm, occ) < 0.05 for occ in occupied_xyxy):
                    patch_resized = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_LINEAR)
                    gain = rng.uniform(0.90, 1.10)
                    if abs(gain - 1.0) > 1e-3:
                        patch_resized = np.clip(patch_resized.astype(np.float32) * gain, 0, 255).astype(np.uint8)
                    canvas[py1:py2, px1:px2] = patch_resized
                    n_xc = (px1 + pw * 0.5) / cw
                    n_yc = (py1 + ph * 0.5) / ch
                    n_w = pw / cw
                    n_h = ph / ch
                    new_boxes.append((cid, n_xc, n_yc, n_w, n_h))
                    occupied_xyxy.append(cand_norm)
                    added_per_class[cid] += 1
                    pastes_here += 1
                    placed = True
                    break
            if not placed:
                continue

            active_cids = [
                c for c in active_cids
                if (train_class_counts[c] + added_per_class[c]) < target_min_boxes
            ]

        if pastes_here == 0:
            continue

        synth_idx += 1
        stem = f"aug_cp_{synth_idx:05d}"
        out_img = dst_images / f"{stem}.png"
        out_lbl = dst_labels / f"{stem}.txt"
        if not imwrite_unicode(out_img, canvas):
            continue
        lines = [f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cid, xc, yc, w, h in new_boxes]
        out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        synth_train_names.append(f"images/{out_img.name}")

    all_train_entries = copied_train_names + synth_train_names
    (dst_dir / "train.txt").write_text("\n".join(all_train_entries) + ("\n" if all_train_entries else ""), encoding="utf-8")
    (dst_dir / "val.txt").write_text("\n".join(copied_val_names) + ("\n" if copied_val_names else ""), encoding="utf-8")
    write_v15_data_yaml(dst_dir)

    return {
        "source_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "target_min_boxes": target_min_boxes,
        "synth_images_created": synth_idx,
        "added_boxes_per_class": {int(k): int(v) for k, v in sorted(added_per_class.items())},
        "final_train_images": len(all_train_entries),
        "final_val_images": len(copied_val_names),
    }


def format_stats_report(stats: Mapping[str, Any]) -> str:
    lines = [
        "=" * 78,
        f"YOLO 15类真值数据集统计报告: {stats['dataset_dir']}",
        "=" * 78,
        f"总图像数: {stats['total_images']} (train={stats['train_images']}, val={stats['val_images']})",
        f"缺失标签: {stats['missing_labels_count']} | 纯背景负样本(空label): {stats['empty_labels_count']} ({stats['background_ratio']:.1%})",
        f"总标注框: {stats['total_boxes']} | MD5重复数: {stats['md5_duplicates']} | 跨集MD5泄漏: {stats['cross_split_md5_leaks']}",
        "-" * 78,
        f"{'ID':>3} | {'类别名称':<20} | {'Train框':>8} | {'Val框':>8} | {'总框数':>8} | {'长尾(<' + str(stats['target_min_boxes']) + ')':<8}",
        "-" * 78,
    ]
    for row in stats["per_class"]:
        flag = "TAIL" if row["total_boxes"] < stats["target_min_boxes"] else "OK"
        lines.append(
            f"{row['class_id']:>3} | {row['class_name']:<20} | {row['train_boxes']:>8} | {row['val_boxes']:>8} | {row['total_boxes']:>8} | {flag}"
        )
    lines.append("=" * 78)
    return "\n".join(lines)


def parse_tail_classes_arg(spec: Optional[str]) -> Optional[Tuple[int, ...]]:
    """解析 CLI `--tail-classes` 参数（逗号/空格分隔的类别 ID 或名称，或 `auto`/`all`）。"""
    if spec is None:
        return DEFAULT_TAIL_CLASSES
    raw = str(spec).strip()
    if not raw:
        return DEFAULT_TAIL_CLASSES
    if raw.lower() in ("auto", "all", "*"):
        return None
    name_to_id = {str(v).lower(): int(k) for k, v in DEFAULT_YOLO_CLASS_NAMES.items()}
    parsed: List[int] = []
    seen: Set[int] = set()
    for tok in re.split(r"[,\s]+", raw):
        t = tok.strip()
        if not t:
            continue
        if t.lstrip("-").isdigit():
            cid = int(t)
        else:
            key = t.lower()
            if key not in name_to_id:
                raise ValueError(f"未知的 --tail-classes 类别名称: {t!r}")
            cid = name_to_id[key]
        if cid not in DEFAULT_YOLO_CLASS_NAMES:
            raise ValueError(f"--tail-classes 类别 ID 越界: {cid} (合法范围 0~{len(DEFAULT_YOLO_CLASS_NAMES) - 1})")
        if cid not in seen:
            seen.add(cid)
            parsed.append(cid)
    return tuple(parsed) if parsed else DEFAULT_TAIL_CLASSES


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="YOLOv11 15类数据集准备、分场次去重划分与 Copy-Paste 长尾扩增")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_V15_DIR), help="目标 15 类数据集目录")
    parser.add_argument("--zip", type=str, default=str(DEFAULT_ZIP_PATH), help="v3 压缩包路径")
    parser.add_argument("--ensure-extracted", action="store_true", help="若目录未解压则从 zip 解压并写入 data.yaml")
    parser.add_argument("--fill-empty-labels", action="store_true", help="自动补齐缺失的空 .txt 标签文件")
    parser.add_argument("--resplit", action="store_true", help="按采集场次/对局前缀 + MD5 去重重新划分 train/val")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例 (默认 0.15)")
    parser.add_argument("--time-gap-minutes", type=float, default=20.0, help="snapshot 时间戳聚类间隔分钟数")
    parser.add_argument("--target-min-boxes", type=int, default=400, help="长尾类目标最小框数阈值 (默认 400)")
    parser.add_argument(
        "--tail-classes",
        type=str,
        default="",
        help="指定 Copy-Paste 扩增的长尾类别 ID 或名称（逗号分隔，或 'auto'/'all'；默认: 1,4,9,10,13,14）",
    )
    parser.add_argument("--max-synth-images", type=int, default=400, help="Copy-Paste 最大合成图数量 (默认 400)")
    parser.add_argument("--augment-copy-paste", action="store_true", help="执行离线前景 Copy-Paste 长尾扩增至独立目录")
    parser.add_argument("--aug-output", type=str, default=str(DEFAULT_AUG_OUTPUT_DIR), help="Copy-Paste 独立增强输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--stats-only", action="store_true", help="只读统计检查 (不修改任何文件)")
    parser.add_argument("--report-json", type=str, default="", help="可选：导出统计报告 JSON 路径")
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset)
    if args.ensure_extracted and not args.stats_only:
        ext_res = ensure_v15_extracted(Path(args.zip), dataset_dir)
        print(f"[*] 数据集就绪: {ext_res}")

    if args.fill_empty_labels:
        fill_res = fill_missing_empty_labels(dataset_dir, dry_run=args.stats_only)
        print(f"[*] 空标签检查: total={fill_res['total_images']}, missing={fill_res['missing_before']}, created={fill_res['created_count']} (dry_run={args.stats_only})")

    if args.resplit and not args.stats_only:
        split_res = deduplicate_and_resplit(
            dataset_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            time_gap_minutes=args.time_gap_minutes,
        )
        print(
            f"[*] 分组去重划分: unique={split_res['unique_md5_images']}, "
            f"groups={split_res['session_group_count']}, units={split_res['split_unit_count']} ({split_res['split_strategy']}), "
            f"train={split_res['train_count']}, val={split_res['val_count']} ({split_res['val_ratio_actual']:.1%})"
        )

    stats = collect_dataset_stats(dataset_dir, target_min_boxes=args.target_min_boxes)
    print(format_stats_report(stats))

    if args.augment_copy_paste and not args.stats_only:
        tail_classes = parse_tail_classes_arg(args.tail_classes)
        aug_res = copy_paste_augment_long_tail(
            dataset_dir,
            Path(args.aug_output),
            target_min_boxes=args.target_min_boxes,
            tail_classes=tail_classes,
            max_synth_images=args.max_synth_images,
            seed=args.seed,
        )
        print(f"[*] Copy-Paste 离线扩增完成: {aug_res}")

    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[*] 统计报告已保存: {rp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
