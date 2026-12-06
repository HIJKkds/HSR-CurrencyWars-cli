# -*- coding: utf-8 -*-
"""
core/agent_bridge/__init__.py - 货币战争「视觉感知 + 模拟操控」接口层公开门面

职责边界：
- 插件 / 接口层（本包）：负责截屏、YOLO/ArcFace/DeepMetric/OCR 视觉感知、状态结构化序列化、
  台账同步、赛季知识库只读查询、坐标系换算与 Win32 拟人键鼠操控（含前台守护与 Kill-Switch 熔断）。
- 外部 Agent：仅负责消费结构化 `ObservationSnapshot` 并下发语义化 `ActionRequest`，专注决策层。
"""
from __future__ import annotations

from core.agent_bridge.protocol import (
    BRIDGE_SCHEMA_VERSION,
    DEFAULT_DAEMON_HOST,
    DEFAULT_DAEMON_PORT,
    ActionRequest,
    ActionResponse,
    ObservationSnapshot,
)


def __getattr__(name: str):
    if name == "CurrencyWarsBridge":
        from core.agent_bridge.runtime import CurrencyWarsBridge

        return CurrencyWarsBridge
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BRIDGE_SCHEMA_VERSION",
    "DEFAULT_DAEMON_HOST",
    "DEFAULT_DAEMON_PORT",
    "ActionRequest",
    "ActionResponse",
    "ObservationSnapshot",
    "CurrencyWarsBridge",
]
