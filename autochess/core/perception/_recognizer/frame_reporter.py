# -*- coding: utf-8 -*-
"""core/perception/_recognizer/frame_reporter.py - 兼容转发层（实现已统一收口到 core.perception.debug_dump）"""
from __future__ import annotations

from core.perception.debug_dump import (  # noqa: F401  —— 实现已收口到 debug_dump，此处仅保留公开路径
    FrameReporter,
    encode_frame_to_bytes_io,
)

__all__ = [
    "encode_frame_to_bytes_io",
    "FrameReporter",
]
