# -*- coding: utf-8 -*-
"""
A:/YOLO/utils/image_io.py - 跨平台中文/Unicode路径安全图像读写工具模块

核心功能：
1. 彻底解决 Windows 平台原生 cv2.imread / cv2.imwrite 在处理含中文字符、特殊符号、
   或者非 ASCII 路径时静默失败 (返回 None / 写入假死) 的底层操作系统缺陷。
2. 读操作: 基于 np.fromfile 读取原始二进制流 + cv2.imdecode 内存解码。
3. 写操作: 基于 cv2.imencode 编码二进制流 + numpy.ndarray.tofile 直接写入文件系统。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

logger = logging.getLogger("YOLO.ImageIO")


def imread_unicode(
    file_path: Union[str, Path],
    flags: int = cv2.IMREAD_COLOR
) -> Optional[np.ndarray]:
    """跨平台 / Windows 中文路径安全的图像读取函数。

    使用二进制流方式从磁盘读取文件数据并经由 OpenCV 解码，保证任何包含
    中文字符或特殊符号的绝对路径均可被正确读取。

    Args:
        file_path: 待读取的图像路径 (str 或 pathlib.Path)。
        flags: cv2.imdecode 的解码标记，默认为 cv2.IMREAD_COLOR (BGR 三通道)。

    Returns:
        成功时返回解码后的 BGR numpy 图像矩阵 (H, W, C)；若文件不存在、
        读取为空或解码失败则返回 None。
    """
    path_str = str(file_path)
    if not os.path.isfile(path_str):
        return None
    try:
        if path_str.isascii():
            img = cv2.imread(path_str, flags)
            if img is None:
                logger.warning(f"OpenCV 读取或解码图像失败: {path_str}")
            return img

        data = np.fromfile(path_str, dtype=np.uint8)
        if data.size == 0:
            logger.warning(f"文件大小为 0 字节，无法读取: {path_str}")
            return None
        img = cv2.imdecode(data, flags)
        if img is None:
            logger.warning(f"OpenCV 解码图像失败: {path_str}")
        return img
    except Exception as exc:
        logger.warning(f"读取图片异常 [{path_str}]: {exc}")
        return None


def imwrite_unicode(
    file_path: Union[str, Path],
    image: np.ndarray,
    ext: Optional[str] = None
) -> bool:
    """跨平台 / Windows 中文路径安全的图像保存函数。

    使用 OpenCV 内存编码为指定格式字节流，并通过 numpy.ndarray.tofile 直接
    写入磁盘，彻底杜绝 Windows 下含有中文路径时 cv2.imwrite 写入失败的问题。
    若目标父级目录不存在，将自动创建。

    Args:
        file_path: 目标保存路径 (str 或 pathlib.Path)。
        image: 待保存的 OpenCV numpy 图像矩阵。
        ext: 指定图像编码格式扩展名 (如 '.png', '.jpg')。若为 None 则从 file_path 自动解析。

    Returns:
        保存成功返回 True，编码或写入失败返回 False。
    """
    if image is None or image.size == 0:
        logger.warning(f"待保存图像为空，无法写入: {file_path}")
        return False

    try:
        path_obj = Path(file_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        target_ext = ext or path_obj.suffix
        if not target_ext:
            target_ext = ".png"
        elif not target_ext.startswith("."):
            target_ext = f".{target_ext}"

        path_str = str(path_obj)
        # 纯 ASCII 路径且扩展名与路径后缀一致时走 cv2.imwrite 零拷贝快速通道
        if path_str.isascii() and path_obj.suffix and target_ext.lower() == path_obj.suffix.lower():
            if cv2.imwrite(path_str, image):
                return True

        success, encoded = cv2.imencode(target_ext, image)
        if not success:
            logger.warning(f"编码图片失败 [{target_ext}]: {file_path}")
            return False

        encoded.tofile(path_str)
        return True
    except Exception as exc:
        logger.warning(f"写入图片异常 [{file_path}]: {exc}")
        return False
