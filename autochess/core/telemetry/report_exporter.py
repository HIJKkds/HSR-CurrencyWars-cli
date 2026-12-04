# -*- coding: utf-8 -*-
"""core/telemetry/report_exporter.py - 战报导出门面（GUI 面板与 CLI 共用、线程安全）。"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional, Union

from core.telemetry.combat_analytics import CombatTelemetryCollector

class ReportExporter:
    """战报导出器：封装 CombatTelemetryCollector 的 HTML 与 JSON 落盘导出。"""
    def __init__(self, telemetry: Optional[CombatTelemetryCollector] = None) -> None:
        self.telemetry: CombatTelemetryCollector = telemetry or CombatTelemetryCollector()
    def compute_summary(self) -> Dict[str, Any]: return self.telemetry.compute_analytics()
    def export_html(self, output_path: Union[str, Path]) -> Path:
        """导出 HTML 复盘战报并返回保存路径。"""
        p = Path(output_path); p.parent.mkdir(parents=True, exist_ok=True); self.telemetry.export_html_report(str(p))
        return p
    def export_json(self, output_path: Union[str, Path]) -> Path:
        """导出 JSON 结构化遥测数据并返回保存路径。"""
        p = Path(output_path); p.parent.mkdir(parents=True, exist_ok=True); self.telemetry.export_json(str(p))
        return p

__all__ = ["ReportExporter"]
