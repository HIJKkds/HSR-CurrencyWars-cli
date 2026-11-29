# -*- coding: utf-8 -*-
"""
core/settings_adapter.py - 无 GUI 依赖的全局配置安全适配器

为 GLOBAL_SETTINGS 中所有不可变配置数据类 (frozen=True) 提供线程安全的原子更新、
自适应类型转换、策略/运行器双向同步与重置默认能力。
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
import json
import logging
import threading
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Set,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from core.settings import (
    GLOBAL_SETTINGS,
    BenchSettings,
    CaptureSettings,
    DeepMetricSettings,
    DetectionLossSettings,
    EconomySettings,
    EquipmentSettings,
    HotkeySettings,
    MouseSettings,
    OCRSettings,
    PlacementSettings,
    SeasonSettings,
    ShopSettings,
    StrategySettings,
    TimingSettings,
    UISettings,
    VisionSettings,
)

logger = logging.getLogger("SettingsAdapter")


def _cast_value_to_type(target_type: Any, value: Any) -> Any:
    if target_type is Any or target_type is None:
        return value

    if isinstance(target_type, str):
        t_clean = target_type.strip().lower()
        if t_clean in ("bool", "boolean"):
            target_type = bool
        elif t_clean in ("int", "integer"):
            target_type = int
        elif t_clean in ("float", "double"):
            target_type = float
        elif t_clean in ("str", "string"):
            target_type = str
        elif "tuple" in t_clean:
            target_type = tuple
        elif "list" in t_clean:
            target_type = list
        elif "frozenset" in t_clean:
            target_type = frozenset
        elif "set" in t_clean:
            target_type = set
        elif "dict" in t_clean:
            target_type = dict

    origin = get_origin(target_type)
    if origin is Union:
        for arg in get_args(target_type):
            if arg is not type(None):
                try:
                    return _cast_value_to_type(arg, value)
                except Exception:
                    pass
        return value

    if origin in (tuple, Tuple) or target_type in (tuple, Tuple):
        if isinstance(value, str):
            v_clean = value.strip()
            if v_clean.startswith("(") and v_clean.endswith(")"):
                v_clean = "[" + v_clean[1:-1] + "]"
            try:
                parsed = json.loads(v_clean)
                if isinstance(parsed, (list, tuple)):
                    return tuple(parsed)
            except Exception:
                pass
            return tuple(x.strip() for x in value.replace("，", ",").split(",") if x.strip())
        return tuple(value)

    if origin in (list, List) or target_type in (list, List):
        if isinstance(value, str):
            try:
                return list(json.loads(value))
            except Exception:
                return [x.strip() for x in value.split(",") if x.strip()]
        return list(value)

    if origin in (set, Set, frozenset, FrozenSet) or target_type in (set, Set, frozenset, FrozenSet):
        cls = frozenset if (origin in (frozenset, FrozenSet) or target_type in (frozenset, FrozenSet)) else set
        if isinstance(value, str):
            try:
                return cls(json.loads(value))
            except Exception:
                return cls(x.strip() for x in value.split(",") if x.strip())
        return cls(value)

    if origin in (dict, Dict) or target_type in (dict, Dict):
        return json.loads(value) if isinstance(value, str) else dict(value)

    if target_type is bool:
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes", "y", "t", "on")
        return bool(value)

    if target_type is int:
        return int(round(float(value.strip() if isinstance(value, str) else value)))

    if target_type is float:
        return float(value)

    if target_type is str:
        return str(value)

    return value


class SettingsAdapter:
    """无 PyQt 依赖的线程安全配置适配器"""

    CATEGORY_MAP: Dict[str, str] = {
        "economy": "economy",
        "shop": "shop",
        "bench": "bench",
        "equipment": "equipment",
        "placement": "placement",
        "ocr": "ocr",
        "ui": "ui",
        "timing": "timing",
        "strategy": "strategy",
        "capture": "capture",
        "mouse": "mouse",
        "detection_loss": "detection_loss",
        "vision": "vision",
        "deep_metric": "deep_metric",
        "season": "season",
        "hotkey": "hotkey",
    }

    DEFAULT_FACTORIES: Dict[str, Callable[[], Any]] = {
        "economy": EconomySettings,
        "shop": ShopSettings,
        "bench": BenchSettings,
        "equipment": EquipmentSettings,
        "placement": PlacementSettings,
        "ocr": OCRSettings,
        "ui": UISettings,
        "timing": TimingSettings,
        "strategy": StrategySettings,
        "capture": CaptureSettings,
        "mouse": MouseSettings,
        "detection_loss": DetectionLossSettings,
        "vision": VisionSettings,
        "deep_metric": DeepMetricSettings,
        "season": SeasonSettings,
        "hotkey": HotkeySettings,
    }

    def __init__(self, settings_instance: Any = GLOBAL_SETTINGS) -> None:
        self.settings = settings_instance
        for attr_name, factory in self.DEFAULT_FACTORIES.items():
            if not hasattr(self.settings, attr_name):
                setattr(self.settings, attr_name, factory())
        self._lock = threading.RLock()
        self._policy_engines: List[Any] = []
        self._runners: List[Any] = []
        self._listeners: List[Callable[[str, str, Any], None]] = []

    def register_policy_engine(self, engine: Any) -> None:
        with self._lock:
            if engine is not None and engine not in self._policy_engines:
                self._policy_engines.append(engine)

    def unregister_policy_engine(self, engine: Any) -> None:
        with self._lock:
            if engine in self._policy_engines:
                self._policy_engines.remove(engine)

    def register_runner(self, runner: Any) -> None:
        with self._lock:
            if runner is not None and runner not in self._runners:
                self._runners.append(runner)

    def unregister_runner(self, runner: Any) -> None:
        with self._lock:
            if runner in self._runners:
                self._runners.remove(runner)

    def add_listener(self, listener: Callable[[str, str, Any], None]) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def _resolve_category(self, category: str) -> str:
        clean_key = str(category or "").strip().lower()
        if clean_key in self.CATEGORY_MAP:
            return self.CATEGORY_MAP[clean_key]
        raise KeyError(f"未知的参数分类: '{category}'")

    def get_setting_object(self, category: str) -> Any:
        with self._lock:
            return getattr(self.settings, self._resolve_category(category))

    def get_setting(self, category: str, param: str) -> Any:
        with self._lock:
            obj = self.get_setting_object(category)
            if not hasattr(obj, param):
                raise AttributeError(f"分类 '{category}' 中不存在参数 '{param}'")
            return getattr(obj, param)

    def update_setting(self, category: str, param: str, value: Any) -> bool:
        with self._lock:
            cat_key = self._resolve_category(category)
            current_obj = getattr(self.settings, cat_key)
            field_dict = {f.name: f for f in fields(current_obj)}
            if param not in field_dict:
                return False

            target_type = field_dict[param].type
            try:
                hints = get_type_hints(type(current_obj))
                if param in hints:
                    target_type = hints[param]
            except Exception:
                pass

            try:
                converted_value = _cast_value_to_type(target_type, value)
                new_obj = replace(current_obj, **{param: converted_value})
                setattr(self.settings, cat_key, new_obj)
            except Exception as e:
                logger.error("更新参数失败 [%s.%s=%s]: %s", cat_key, param, value, e)
                return False

            self._propagate_update(cat_key, param, converted_value)
            for listener in list(self._listeners):
                try:
                    listener(cat_key, param, converted_value)
                except Exception:
                    pass
            return True

    def _propagate_update(self, category: str, param: str, value: Any) -> None:
        for pe in self._policy_engines:
            try:
                if category == "bench":
                    if param == "max_support_units" and hasattr(pe, "max_support_units"):
                        pe.max_support_units = int(value)
                    elif param == "low_score_sell_threshold" and hasattr(pe, "LOW_SCORE_SELL_THRESHOLD"):
                        pe.LOW_SCORE_SELL_THRESHOLD = float(value)
                    elif param == "high_cost_support_roles":
                        roles = tuple(str(x).strip() for x in (value or ()) if str(x).strip())
                        if hasattr(pe, "set_high_cost_support_roles"):
                            pe.set_high_cost_support_roles(roles)
                        elif hasattr(pe, "high_cost_support_roles"):
                            pe.high_cost_support_roles = set(roles)
            except Exception:
                pass

        if category == "season":
            try:
                eq = getattr(self.settings, "equipment", None)
                if eq and hasattr(eq, "ignored_tool_items"):
                    current_ignored = set(eq.ignored_tool_items)
                    if param == "czbs":
                        tokens = {"czbs", "jmczbs", "拆装扳手", "精密拆装扳手"}
                        current_ignored.difference_update(tokens) if value else current_ignored.update(tokens)
                    elif param == "yjl":
                        tokens = {"yjl", "冶金炉", "重铸器", "重组器"}
                        current_ignored.difference_update(tokens) if value else current_ignored.update(tokens)
                    setattr(self.settings, "equipment", replace(eq, ignored_tool_items=frozenset(current_ignored)))
            except Exception:
                pass

        if category == "capture" and param == "capture_backend":
            try:
                import core.infra.capture as cap_mod

                shared_cap = getattr(cap_mod, "_SHARED_CAPTURE_INSTANCE", None)
                if shared_cap is not None:
                    shared_cap.set_capture_backend(None, restart_if_running=True)
            except Exception:
                pass

        for runner in self._runners:
            try:
                pe = getattr(runner, "policy_engine", None)
                if pe is not None and pe not in self._policy_engines:
                    self.register_policy_engine(pe)
            except Exception:
                pass

    def get_all_settings(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            result: Dict[str, Dict[str, Any]] = {}
            for cat_key in self.DEFAULT_FACTORIES:
                obj = getattr(self.settings, cat_key, None)
                if is_dataclass(obj):
                    cat_dict: Dict[str, Any] = {}
                    for f in fields(obj):
                        val = getattr(obj, f.name)
                        if isinstance(val, (frozenset, set)):
                            cat_dict[f.name] = sorted(list(val))
                        elif isinstance(val, tuple):
                            cat_dict[f.name] = list(val)
                        else:
                            cat_dict[f.name] = val
                    result[cat_key] = cat_dict
            return result

    def reset_defaults(self, category: Optional[str] = None) -> None:
        with self._lock:
            targets = [self._resolve_category(category)] if category else list(self.DEFAULT_FACTORIES.keys())
            for cat_key in targets:
                setattr(self.settings, cat_key, self.DEFAULT_FACTORIES[cat_key]())
