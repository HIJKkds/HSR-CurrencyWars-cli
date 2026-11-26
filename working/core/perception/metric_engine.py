# -*- coding: utf-8 -*-
"""
core/perception/metric_engine.py - 深度度量对比学习推理引擎 (规范化感知包门面)
统一桥接 A:\YOLO\deep_metric\metric_engine.py，杜绝跨盘散装挂载与 IDE 未解析告警。
"""
from __future__ import annotations

from core.infra.config import config

config.ensure_environment()

from deep_metric.metric_engine import DeepMetricEngine, imread_unicode

__all__ = ["DeepMetricEngine", "imread_unicode"]
