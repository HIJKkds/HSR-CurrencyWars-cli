# -*- coding: utf-8 -*-
"""A:/YOLO/utils/image_io.py - 跨平台中文/Unicode 路径安全的 cv2 图像读写。

读: np.fromfile -> cv2.imdecode；写: cv2.imencode -> ndarray.tofile。
彻底规避 Windows 下非 ASCII 路径 cv2.imread/imwrite 静默失败。
"""
from __future__ import annotations

import logging
import os; from pathlib import Path; from typing import Optional, Union

import cv2
import numpy as np

logger = logging.getLogger("YOLO.ImageIO")

def imread_unicode(file_path: Union[str, Path], flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """中文路径安全读取；文件缺失、空文件或解码失败返回 None。"""; path_str = str(file_path)
    if not os.path.isfile(path_str): return None
    try:
        if path_str.isascii():
            img = cv2.imread(path_str, flags)
            if img is None: logger.warning(f"OpenCV 读取或解码图像失败: {path_str}")
            return img
        data = np.fromfile(path_str, dtype=np.uint8)
        if data.size == 0: logger.warning(f"文件大小为 0 字节，无法读取: {path_str}"); return None
        img = cv2.imdecode(data, flags)
        if img is None: logger.warning(f"OpenCV 解码图像失败: {path_str}")
        return img
    except Exception as exc: logger.warning(f"读取图片异常 [{path_str}]: {exc}"); return None

def imwrite_unicode(file_path: Union[str, Path], image: np.ndarray, ext: Optional[str] = None) -> bool:
    """中文路径安全保存(自动建父目录)；成功 True，编码或写入失败 False。"""
    if image is None or image.size == 0: logger.warning(f"待保存图像为空，无法写入: {file_path}"); return False
    try:
        path_obj = Path(file_path); path_obj.parent.mkdir(parents=True, exist_ok=True); target_ext = ext or path_obj.suffix or ".png"
        if not target_ext.startswith("."): target_ext = f".{target_ext}"
        path_str = str(path_obj)
        # 纯 ASCII 路径且扩展名一致时走 cv2.imwrite 零拷贝快速通道
        if path_str.isascii() and path_obj.suffix and target_ext.lower() == path_obj.suffix.lower():
            if cv2.imwrite(path_str, image): return True
        success, encoded = cv2.imencode(target_ext, image)
        if not success: logger.warning(f"编码图片失败 [{target_ext}]: {file_path}"); return False
        encoded.tofile(path_str); return True
    except Exception as exc: logger.warning(f"写入图片异常 [{file_path}]: {exc}"); return False
