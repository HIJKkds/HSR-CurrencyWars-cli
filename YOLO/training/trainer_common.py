# -*- coding: utf-8 -*-
"""
A:/YOLO/training/trainer_common.py - YOLO 训练与导出公共工具库

核心功能：
1. 数据集缓存清理：清理历史 .cache 文件，确保新增或修正标注 100% 实时生效；
2. 跨平台/异机路径自愈与计数：解析 train.txt 与 val.txt，若旧绝对路径在异机不存在，
   自动回退为本地 `dataset_dir / "images" / Path(line).name` 并自愈更新索引；
3. 历史最优模型按时间戳安全备份：自动归档至 `runs/my_model/weights/backups/`；
4. ONNX 端侧模型标准化导出 (启用 dynamic 动态轴与 onnxslim 结构简化)；
5. 验证集全要素评估指标格式化打印。
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger("TrainerCommon")


def clean_dataset_caches(dataset_dir: Union[str, Path]) -> List[str]:
    """清理数据集目录中的全部 Ultralytics 标签缓存文件 (*.cache)。

    Args:
        dataset_dir: 数据集根目录 (如 my_dataset)。

    Returns:
        成功删除的缓存文件名称列表。
    """
    d_path = Path(dataset_dir)
    if not d_path.exists():
        return []
    cleaned: List[str] = []
    for cache_f in d_path.rglob("*.cache"):
        try:
            if cache_f.is_file():
                cache_f.unlink()
                cleaned.append(cache_f.name)
                logger.info(f"已清理历史标签缓存文件: {cache_f}")
        except Exception as exc:
            logger.warning(f"清理缓存文件异常 [{cache_f}]: {exc}")
    return cleaned


def resolve_and_verify_dataset(dataset_dir: Union[str, Path]) -> Dict[str, Any]:
    """解析并校验 train.txt 与 val.txt，具备异机旧绝对路径自动回退自愈能力。

    若 train.txt / val.txt 中记录的历史绝对路径在当前系统不存在，但图像位于本地
    `dataset_dir / "images" / filename`，则自动重写该索引文件实现跨机自愈。

    Args:
        dataset_dir: 数据集根目录 (如 my_dataset)。

    Returns:
        包含 train_count, val_count, train_paths, val_paths, repaired 等字段的字典。
    """
    d_path = Path(dataset_dir)
    train_txt = d_path / "train.txt"
    val_txt = d_path / "val.txt"
    images_dir = d_path / "images"

    # 预索引本地 images 目录，将异机回退校验从逐行 stat 系统调用降为 O(1) 字典查找
    local_image_map: Dict[str, str] = {}
    if images_dir.is_dir():
        for entry in os.scandir(images_dir):
            if entry.is_file():
                local_image_map[entry.name] = os.path.abspath(entry.path)

    res: Dict[str, Any] = {
        "train_count": 0,
        "val_count": 0,
        "train_paths": [],
        "val_paths": [],
        "repaired": False,
    }

    for split, txt_path in [("train", train_txt), ("val", val_txt)]:
        if not txt_path.exists():
            logger.warning(f"数据集划分索引文件不存在: {txt_path}")
            continue

        raw_lines = [l.strip() for l in txt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        resolved_lines: List[str] = []
        needs_rewrite = False
        missing_count = 0

        for line in raw_lines:
            if os.path.exists(line):
                resolved_lines.append(os.path.abspath(line))
            else:
                # 跨平台异机路径回退自愈逻辑 (同时兼容 Windows '\' 与 POSIX '/')
                filename = line.replace("\\", "/").rsplit("/", 1)[-1]
                fallback_resolved = local_image_map.get(filename)
                if fallback_resolved is not None:
                    resolved_lines.append(fallback_resolved)
                    needs_rewrite = True
                else:
                    rel_candidate = d_path / line
                    if rel_candidate.exists():
                        resolved_lines.append(str(rel_candidate.resolve()))
                        needs_rewrite = True
                    else:
                        missing_count += 1
                        logger.warning(f"样本图片在当前磁盘完全缺失: {line}")

        if needs_rewrite and missing_count == 0 and len(resolved_lines) == len(raw_lines):
            try:
                txt_path.write_text("\n".join(resolved_lines) + "\n", encoding="utf-8")
                logger.info(f"[{split}.txt] 跨机路径已成功自愈重写: {len(resolved_lines)} 条有效路径。")
                res["repaired"] = True
            except Exception as exc:
                logger.error(f"自愈重写 {txt_path} 失败: {exc}")
        elif needs_rewrite and missing_count > 0:
            logger.warning(f"[{split}.txt] 存在 {missing_count} 条磁盘缺失样本，跳过重写以避免破坏性截断索引。")

        res[f"{split}_count"] = len(resolved_lines)
        res[f"{split}_paths"] = resolved_lines

    return res


def backup_weights(
    weights_dir: Union[str, Path],
    target_backup_name: Optional[str] = None
) -> Optional[Path]:
    """将生产最优模型 best.pt 安全备份至 weights/backups/ 归档子目录。

    Args:
        weights_dir: 模型权重目录 (如 runs/my_model/weights)。
        target_backup_name: 可选的固定命名前缀备份名 (如 'best_backup_before_retrain.pt')。

    Returns:
        生成的备份文件路径，若 best.pt 不存在则返回 None。
    """
    w_dir = Path(weights_dir)
    best_pt = w_dir / "best.pt"
    if not best_pt.exists():
        logger.info(f"未检测到生产模型 {best_pt}，跳过备份。")
        return None

    backups_dir = w_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    timestamped_backup = backups_dir / f"best_backup_{timestamp}.pt"
    shutil.copy2(str(best_pt), str(timestamped_backup))
    logger.info(f"生产模型已按时间戳归档至: {timestamped_backup}")

    if target_backup_name:
        named_backup = backups_dir / target_backup_name
        if not named_backup.exists():
            shutil.copy2(str(timestamped_backup), str(named_backup))
            logger.info(f"生产模型已同步保存阶段性备份: {named_backup}")

    return timestamped_backup


def export_onnx(
    model_or_weights: Union["YOLO", str, Path],
    imgsz: int = 960,
    dynamic: bool = True,
    simplify: bool = True,
    half: bool = False
) -> str:
    """将 YOLO 模型导出为标准化端侧 ONNX 模型。

    Args:
        model_or_weights: YOLO 实例对象或模型文件路径。
        imgsz: 输入分辨率，默认 960。
        dynamic: 是否启用动态 Batch/HW 尺寸轴。
        simplify: 是否使用 onnxslim 简化模型计算图。
        half: 是否导出 FP16 半精度加速模型。

    Returns:
        导出的 ONNX 文件绝对路径。
    """
    if isinstance(model_or_weights, (str, Path)):
        from ultralytics import YOLO
        model = YOLO(str(model_or_weights))
    else:
        model = model_or_weights

    export_args: Dict[str, Any] = {
        "format": "onnx",
        "imgsz": imgsz,
        "dynamic": dynamic,
        "simplify": simplify,
    }
    if half:
        export_args["half"] = True

    logger.info(f"正在导出 YOLO 模型为 ONNX [imgsz={imgsz}, dynamic={dynamic}, half={half}]...")
    out_path = model.export(**export_args)
    logger.info(f"ONNX 模型导出成功: {out_path}")
    return str(out_path)


def print_val_metrics(val_metrics, class_names: Optional[Dict[int, str]] = None) -> None:
    """美化打印 Ultralytics YOLO 验证集评估指标汇总报告。

    Args:
        val_metrics: model.val() 的返回对象。
        class_names: 类别 ID 到名称的映射字典。
    """
    print("\n" + "=" * 75)
    print("                      YOLO 验证集详细性能评测汇总")
    print("=" * 75)
    try:
        box = val_metrics.box
        print("【整体指标 (Overall Metrics)】")
        print(f"  - Precision (精准率):  {box.mp:.4f}")
        print(f"  - Recall    (召回率):  {box.mr:.4f}")
        print(f"  - mAP@0.5:             {box.map50:.4f}")
        print(f"  - mAP@0.5:0.95:        {box.map:.4f}")

        if hasattr(val_metrics, "speed") and "inference" in val_metrics.speed:
            print(f"  - 推理延迟:            {val_metrics.speed['inference']:.2f} ms / 图像")

        print("\n【各类别详细指标 (Per-Class Performance)】")
        print(f" {'ID':<3} | {'类别名称 (Class)':<15} | {'Precision':<9} | {'Recall':<9} | {'mAP50':<9} | {'mAP50-95':<9}")
        print("-" * 75)

        for i, cid in enumerate(box.ap_class_index):
            if isinstance(class_names, dict):
                cname = class_names.get(cid, class_names.get(str(cid), f"class_{cid}"))
            elif isinstance(class_names, (list, tuple)) and 0 <= cid < len(class_names):
                cname = class_names[cid]
            else:
                cname = f"class_{cid}"
            p = box.p[i] if i < len(box.p) else 0.0
            r = box.r[i] if i < len(box.r) else 0.0
            m50 = box.ap50[i] if i < len(box.ap50) else 0.0
            m = box.ap[i] if i < len(box.ap) else 0.0
            print(f" {cid:<3} | {cname:<15} | {p:<9.4f} | {r:<9.4f} | {m50:<9.4f} | {m:<9.4f}")
    except Exception as exc:
        print(f"[-] 打印评测指标异常: {exc}")
    print("=" * 75 + "\n")


def find_base_weights(yolo_root: Union[str, Path]) -> Path:
    """按规范顺序查找官方或已有预训练基底模型。

    查找顺序：
    1. yolo_root / "weights" / "yolo11n.pt"
    2. yolo_root / "weights" / "yolo26n.pt"
    3. yolo_root / "yolo11n.pt"

    Args:
        yolo_root: YOLO 工程根目录。

    Returns:
        找到的预训练模型权重路径。
    """
    root = Path(yolo_root)
    candidates = [
        root / "weights" / "yolo11n.pt",
        root / "weights" / "yolo26n.pt",
        root / "yolo11n.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]
