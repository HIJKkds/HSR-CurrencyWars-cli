# -*- coding: utf-8 -*-
"""DeepMetric 槽位预处理唯一事实源。

通道顺序无关(传 BGR 得 BGR)：仅规整通道数/位深，灰度/灰度+Alpha 扩展为 3 通道；
插值由 **像素面积** 决定 (降采样 INTER_AREA / 上采样 INTER_LINEAR)，同尺寸零拷贝返回。
metric_engine / arcface_onnx / slot_randomizer 必须共用本语义以免 train/serve skew。
"""
from __future__ import annotations

from typing import Tuple, Union

import cv2
import numpy as np

# 预处理契约指纹：任何改变重采样/通道语义的改动都必须同步更新，用于检测 train/serve skew。
PREPROCESS_FINGERPRINT = "slot-rgb-v1|down=INTER_AREA|up=INTER_LINEAR|square-center-free"

TargetSize = Union[int, Tuple[int, int]]

def _normalize_target_size(target_size: TargetSize) -> Tuple[int, int]:
    """int(正方形) 或 (w, h) 归一化为 (w, h)，非法尺寸收敛到 >= 1。"""
    if isinstance(target_size, (int, np.integer)): side = max(1, int(target_size)); return side, side
    if isinstance(target_size, (tuple, list, np.ndarray)) and len(target_size) == 2:
        try: return max(1, int(target_size[0])), max(1, int(target_size[1]))
        except (TypeError, ValueError): pass
    raise ValueError(f"resize_slot_rgb: 非法 target_size={target_size!r}，应为 int 或 (w, h)")

def _to_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """把 2/3/4 通道图像规整为 3 通道 uint8 (仅通道数/位深规整，不改变颜色通道顺序)。"""; arr = np.asarray(image)
    if arr.ndim == 2: out = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim != 3: raise ValueError(f"resize_slot_rgb: 不支持的图像形状 {arr.shape!r}")
    elif (n_ch := int(arr.shape[2])) in (1, 2):  # 灰度 / 灰度+Alpha：丢弃 Alpha 保留亮度
        out = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif n_ch == 4: out = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif n_ch > 4: out = np.ascontiguousarray(arr[:, :, :3])
    else: out = arr
    return out if out.dtype == np.uint8 else np.clip(out, 0, 255).astype(np.uint8)

def resize_slot_rgb(image_bgr: np.ndarray, target_size: TargetSize) -> np.ndarray:
    """槽位裁切 -> 目标 (h, w) 的 C 连续 uint8 三通道图。

    已同尺寸时返回入参对象本身(零拷贝)；空/None 输入返回全零图，绝不抛异常。
    """
    target_w, target_h = _normalize_target_size(target_size)
    blank = np.zeros((target_h, target_w, 3), np.uint8)
    if image_bgr is None: return blank
    arr = np.asarray(image_bgr)
    if arr.size == 0 or arr.ndim < 2: return blank
    bgr = _to_bgr_uint8(arr); src_h, src_w = bgr.shape[:2]
    if src_h <= 0 or src_w <= 0: return blank
    if src_h == target_h and src_w == target_w: return bgr
    # 面积判定避免 40x200 -> 112x112 这类"某边放大但整体降采样"的歧义
    interp = cv2.INTER_AREA if (target_w * target_h) <= (src_w * src_h) else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(bgr, (target_w, target_h), interpolation=interp), dtype=np.uint8)

__all__ = ["PREPROCESS_FINGERPRINT", "resize_slot_rgb"]
