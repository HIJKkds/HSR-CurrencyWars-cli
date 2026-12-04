# -*- coding: utf-8 -*-
"""core/settings_adapter.py - 无 GUI 依赖的全局配置安全适配器

为 GLOBAL_SETTINGS 中所有不可变配置数据类 (frozen=True) 提供线程安全的原子更新、
自适应类型转换、策略/运行器双向同步与重置默认能力。
"""
from __future__ import annotations

from dataclasses import MISSING, fields, is_dataclass, replace
import json
import logging
import threading
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple, Union, get_args, get_origin, get_type_hints

from core.settings import GLOBAL_SETTINGS, GameSettings

logger = logging.getLogger("SettingsAdapter")

_STR_TYPES = {"bool": bool, "boolean": bool, "int": int, "integer": int, "float": float, "double": float,
              "str": str, "string": str, "tuple": tuple, "list": list, "frozenset": frozenset, "set": set, "dict": dict}


def _cast_value_to_type(target_type: Any, value: Any) -> Any:
    """把外部输入（多为字符串）自适应转换为目标注解类型；无法识别时原样返回。"""
    if target_type is Any or target_type is None:
        return value
    if isinstance(target_type, str):
        clean = target_type.strip().lower()
        for token, resolved in _STR_TYPES.items():
            if (token in clean) if token in ("tuple", "list", "frozenset", "set", "dict") else (clean == token):
                target_type = resolved
                break

    origin = get_origin(target_type)
    if origin is Union:
        for arg in get_args(target_type):
            if arg is not type(None):
                try:
                    return _cast_value_to_type(arg, value)
                except Exception:
                    pass
        return value

    def _split(text: str) -> List[str]:
        return [x.strip() for x in text.replace("，", ",").split(",") if x.strip()]

    if origin in (tuple, Tuple) or target_type in (tuple, Tuple):
        if isinstance(value, str):
            clean = value.strip()
            if clean.startswith("(") and clean.endswith(")"):
                clean = "[" + clean[1:-1] + "]"
            try:
                parsed = json.loads(clean)
                if isinstance(parsed, (list, tuple)):
                    return tuple(parsed)
            except Exception:
                pass
            return tuple(_split(value))
        return tuple(value)

    if origin in (list, List) or target_type in (list, List):
        if isinstance(value, str):
            try:
                return list(json.loads(value))
            except Exception:
                return _split(value)
        return list(value)

    if origin in (set, Set, frozenset, FrozenSet) or target_type in (set, Set, frozenset, FrozenSet):
        cls = frozenset if (origin in (frozenset, FrozenSet) or target_type in (frozenset, FrozenSet)) else set
        if isinstance(value, str):
            try:
                return cls(json.loads(value))
            except Exception:
                return cls(_split(value))
        return cls(value)

    if origin in (dict, Dict) or target_type in (dict, Dict):
        return json.loads(value) if isinstance(value, str) else dict(value)
    if target_type is bool:
        return value.strip().lower() in ("true", "1", "yes", "y", "t", "on") if isinstance(value, str) else bool(value)
    if target_type is int:
        return int(round(float(value.strip() if isinstance(value, str) else value)))
    if target_type is float:
        return float(value)
    if target_type is str:
        return str(value)
    return value


class SettingsAdapter:
    """无 PyQt 依赖的线程安全配置适配器（分类映射与默认工厂全部由 GameSettings 反射派生）。"""

    CATEGORY_MAP: Dict[str, str] = {f.name: f.name for f in fields(GameSettings)}
    DEFAULT_FACTORIES: Dict[str, Callable[[], Any]] = {
        f.name: f.default_factory for f in fields(GameSettings) if f.default_factory is not MISSING}  # type: ignore[misc]

    def __init__(self, settings_instance: Any = GLOBAL_SETTINGS) -> None:
        self.settings = settings_instance
        for attr_name, factory in self.DEFAULT_FACTORIES.items():
            if not hasattr(self.settings, attr_name):
                setattr(self.settings, attr_name, factory())
        self._lock = threading.RLock()
        self._policy_engines: List[Any] = []
        self._runners: List[Any] = []
        self._listeners: List[Callable[[str, str, Any], None]] = []

    def _register(self, bucket: str, item: Any) -> None:
        with self._lock:
            target = getattr(self, bucket)
            if item is not None and item not in target:
                target.append(item)

    def _unregister(self, bucket: str, item: Any) -> None:
        with self._lock:
            target = getattr(self, bucket)
            if item in target:
                target.remove(item)

    def register_policy_engine(self, engine: Any) -> None:
        self._register("_policy_engines", engine)

    def unregister_policy_engine(self, engine: Any) -> None:
        self._unregister("_policy_engines", engine)

    def register_runner(self, runner: Any) -> None:
        self._register("_runners", runner)

    def unregister_runner(self, runner: Any) -> None:
        self._unregister("_runners", runner)

    def add_listener(self, listener: Callable[[str, str, Any], None]) -> None:
        self._register("_listeners", listener)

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
        """原子替换某分类下的单个参数并广播（失败仅记录日志并返回 False）。"""
        with self._lock:
            cat_key = self._resolve_category(category)
            current_obj = getattr(self.settings, cat_key)
            field_dict = {f.name: f for f in fields(current_obj)}
            if param not in field_dict:
                return False
            target_type = field_dict[param].type
            try:
                hints = get_type_hints(type(current_obj))
                target_type = hints.get(param, target_type)
            except Exception:
                pass
            try:
                converted_value = _cast_value_to_type(target_type, value)
                setattr(self.settings, cat_key, replace(current_obj, **{param: converted_value}))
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
        """把配置变更同步到已注册的策略引擎 / 运行时子系统。"""
        for pe in self._policy_engines:
            try:
                if category != "bench":
                    continue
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
                equipment = getattr(self.settings, "equipment", None)
                if equipment and hasattr(equipment, "ignored_tool_items"):
                    current_ignored = set(equipment.ignored_tool_items)
                    tokens = {"czbs", "jmczbs", "拆装扳手", "精密拆装扳手"} if param == "czbs" else (
                        {"yjl", "冶金炉", "重铸器", "重组器"} if param == "yjl" else set())
                    if tokens:
                        current_ignored.difference_update(tokens) if value else current_ignored.update(tokens)
                        setattr(self.settings, "equipment", replace(equipment, ignored_tool_items=frozenset(current_ignored)))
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
        """导出全部分类参数（集合转排序列表、元组转列表，保证 JSON 可序列化）。"""
        with self._lock:
            result: Dict[str, Dict[str, Any]] = {}
            for cat_key in self.DEFAULT_FACTORIES:
                obj = getattr(self.settings, cat_key, None)
                if not is_dataclass(obj):
                    continue
                cat_dict: Dict[str, Any] = {}
                for f in fields(obj):
                    val = getattr(obj, f.name)
                    cat_dict[f.name] = sorted(val) if isinstance(val, (frozenset, set)) else (
                        list(val) if isinstance(val, tuple) else val)
                result[cat_key] = cat_dict
            return result

    def reset_defaults(self, category: Optional[str] = None) -> None:
        with self._lock:
            targets = [self._resolve_category(category)] if category else list(self.DEFAULT_FACTORIES.keys())
            for cat_key in targets:
                setattr(self.settings, cat_key, self.DEFAULT_FACTORIES[cat_key]())

