"""api/preferences_service.py - 前台用户偏好与辅助道具开关持久化服务"""
from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any, Dict, Optional

from pydantic import ValidationError

from api.event_bus import EventBus
from api.schemas import ToolSwitches, UserPreferences
from core.infra.atomic_io import atomic_write_json, read_json_safe
from core.settings import GLOBAL_SETTINGS
from core.settings_adapter import SettingsAdapter

logger = logging.getLogger("CurrencyWarAPI.Preferences")

class PreferencesValidationError(ValueError):
    """前台偏好/道具开关校验失败（路由层统一映射为 HTTP 422）。"""

def _format_validation_error(exc: ValidationError) -> str:
    parts = [(f"{'.'.join(map(str, e['loc']))}: {e.get('msg', '')}" if e.get("loc") else str(e.get("msg", "")))
             for e in exc.errors()]
    return "; ".join(parts) or "偏好校验失败"

class PreferencesService:
    """管理 data/desktop_preferences.json 的读写与核心道具开关同步"""
    def __init__(self, project_root: Optional[Path] = None, event_bus: Optional[EventBus] = None,
                 settings_adapter: Optional[SettingsAdapter] = None) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        self.file_path = self.project_root / "data" / "desktop_preferences.json"
        self._event_bus, self._lock = event_bus, threading.RLock()
        self._adapter = settings_adapter or SettingsAdapter(GLOBAL_SETTINGS)
        self._prefs, self._tools = self._load_preferences(), self._load_tools()
    def _read_raw(self) -> Dict[str, Any]:
        data = read_json_safe(self.file_path, default={}, warn_on_error=False)
        return data if isinstance(data, dict) else {}
    def _save_raw(self) -> None:
        atomic_write_json(self.file_path, {"preferences": self._prefs.model_dump(),
                                           "tools": self._tools.model_dump()}, indent=2)
    def _emit(self, topic: str, payload: Any) -> None:
        if self._event_bus is not None: self._event_bus.publish(topic, payload)
    def _load_preferences(self) -> UserPreferences:
        raw = self._read_raw().get("preferences")
        if isinstance(raw, dict):
            try: return UserPreferences(**raw)
            except Exception: pass
        return UserPreferences()
    def _load_tools(self) -> ToolSwitches:
        raw = self._read_raw().get("tools")
        if isinstance(raw, dict):
            try:
                switches = ToolSwitches(**raw)
                self._sync_tools_to_core(switches)
                return switches
            except Exception: pass
        return ToolSwitches(
            enable_wrench_guard=bool(getattr(GLOBAL_SETTINGS.season, "czbs", True)),
            enable_furnace_reforge=bool(getattr(GLOBAL_SETTINGS.season, "yjl", True)))
    def _sync_tools_to_core(self, switches: ToolSwitches) -> None:
        self._adapter.update_setting("season", "czbs", bool(switches.enable_wrench_guard))
        self._adapter.update_setting("season", "yjl", bool(switches.enable_furnace_reforge))
    def get_preferences(self) -> UserPreferences:
        with self._lock: return self._prefs
    def update_preferences(self, patch: Dict[str, Any]) -> UserPreferences:
        """增量更新前台偏好；非法取值抛 PreferencesValidationError（路由层转 422）。"""
        if not isinstance(patch, dict): raise PreferencesValidationError("偏好补丁必须是 JSON 对象")
        with self._lock:
            merged = self._prefs.model_dump()
            unknown = [k for k in patch if k not in merged]
            for k, v in patch.items():
                if k in merged: merged[k] = v
            if unknown: logger.warning("忽略未知偏好字段: %s", unknown)
            try: self._prefs = UserPreferences(**merged)
            except ValidationError as exc: raise PreferencesValidationError(_format_validation_error(exc)) from exc
            self._save_raw()
            self._emit("preferences.updated", self._prefs.model_dump())
            return self._prefs
    def get_tools(self) -> ToolSwitches:
        with self._lock: return self._tools
    def update_tools(self, patch: Dict[str, Any]) -> ToolSwitches:
        with self._lock:
            merged = self._tools.model_dump()
            for k, v in patch.items():
                if k in merged: merged[k] = bool(v)
            self._tools = ToolSwitches(**merged)
            self._sync_tools_to_core(self._tools)
            self._save_raw()
            self._emit("tools.updated", self._tools.model_dump())
            return self._tools
    def reset_defaults(self) -> Dict[str, Any]:
        """仅重置前台偏好与道具开关为默认值"""
        with self._lock:
            self._prefs, self._tools = UserPreferences(), ToolSwitches()
            self._sync_tools_to_core(self._tools)
            self._save_raw()
            self._emit("preferences.updated", self._prefs.model_dump())
            self._emit("tools.updated", self._tools.model_dump())
            return {"preferences": self._prefs.model_dump(), "tools": self._tools.model_dump()}