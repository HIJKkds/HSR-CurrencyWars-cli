# -*- coding: utf-8 -*-
"""
api/preferences_service.py - 前台用户偏好与辅助道具开关持久化服务

只保存面向使用者的前台偏好（深浅色、悬浮窗、托盘、快捷键）与道具开关（拆装扳手、冶金炉），
并支持纯净的前台配置导出/导入/恢复默认，绝不向前端暴露后端底层参数。
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Dict, Optional

from api.event_bus import EventBus
from api.schemas import ToolSwitches, UserPreferences
from core.settings import GLOBAL_SETTINGS
from core.settings_adapter import SettingsAdapter


class PreferencesService:
    """管理 data/desktop_preferences.json 的读写与核心道具开关同步"""

    def __init__(
        self,
        project_root: Optional[Path] = None,
        event_bus: Optional[EventBus] = None,
        settings_adapter: Optional[SettingsAdapter] = None,
    ) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        self.file_path = self.project_root / "data" / "desktop_preferences.json"
        self._event_bus = event_bus
        self._adapter = settings_adapter or SettingsAdapter(GLOBAL_SETTINGS)
        self._lock = threading.RLock()
        self._prefs = self._load_preferences()
        self._tools = self._load_tools()

    def _read_raw(self) -> Dict[str, Any]:
        if not self.file_path.exists():
            return {}
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_raw(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "preferences": self._prefs.model_dump(),
            "tools": self._tools.model_dump(),
        }
        tmp = self.file_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.file_path)

    def _load_preferences(self) -> UserPreferences:
        raw = self._read_raw().get("preferences")
        if isinstance(raw, dict):
            try:
                return UserPreferences(**raw)
            except Exception:
                pass
        return UserPreferences()

    def _load_tools(self) -> ToolSwitches:
        raw = self._read_raw().get("tools")
        if isinstance(raw, dict):
            try:
                switches = ToolSwitches(**raw)
                self._sync_tools_to_core(switches)
                return switches
            except Exception:
                pass
        return ToolSwitches(
            enable_wrench_guard=bool(getattr(GLOBAL_SETTINGS.season, "czbs", True)),
            enable_furnace_reforge=bool(getattr(GLOBAL_SETTINGS.season, "yjl", True)),
        )

    def _sync_tools_to_core(self, switches: ToolSwitches) -> None:
        self._adapter.update_setting("season", "czbs", bool(switches.enable_wrench_guard))
        self._adapter.update_setting("season", "yjl", bool(switches.enable_furnace_reforge))

    def get_preferences(self) -> UserPreferences:
        with self._lock:
            return self._prefs

    def update_preferences(self, patch: Dict[str, Any]) -> UserPreferences:
        with self._lock:
            merged = self._prefs.model_dump()
            for k, v in patch.items():
                if k in merged:
                    merged[k] = v
            self._prefs = UserPreferences(**merged)
            self._save_raw()
            if self._event_bus is not None:
                self._event_bus.publish("preferences.updated", self._prefs.model_dump())
            return self._prefs

    def get_tools(self) -> ToolSwitches:
        with self._lock:
            return self._tools

    def update_tools(self, patch: Dict[str, Any]) -> ToolSwitches:
        with self._lock:
            merged = self._tools.model_dump()
            for k, v in patch.items():
                if k in merged:
                    merged[k] = bool(v)
            self._tools = ToolSwitches(**merged)
            self._sync_tools_to_core(self._tools)
            self._save_raw()
            if self._event_bus is not None:
                self._event_bus.publish("tools.updated", self._tools.model_dump())
            return self._tools

    def reset_defaults(self) -> Dict[str, Any]:
        """仅重置前台偏好与道具开关为默认值"""
        with self._lock:
            self._prefs = UserPreferences()
            self._tools = ToolSwitches()
            self._sync_tools_to_core(self._tools)
            self._save_raw()
            if self._event_bus is not None:
                self._event_bus.publish("preferences.updated", self._prefs.model_dump())
                self._event_bus.publish("tools.updated", self._tools.model_dump())
            return {
                "preferences": self._prefs.model_dump(),
                "tools": self._tools.model_dump(),
            }
