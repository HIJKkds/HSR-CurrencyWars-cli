# -*- coding: utf-8 -*-
"""core/settings_adapter.py - 无 GUI 依赖的全局配置安全适配器

为 GLOBAL_SETTINGS 中所有不可变配置数据类 (frozen=True) 提供线程安全的原子更新、
自适应类型转换、策略/运行器双向同步与重置默认能力。

设计要点:
* 同一个 settings 实例 (按 ``id(settings_instance)`` 归一) 共享同一把可重入锁与同一份
  订阅表 (策略引擎 / 运行器 / 监听器)，因此多个 SettingsAdapter 包装同一个
  GLOBAL_SETTINGS 时不会各自为政、互相覆盖。
* 数值入参统一走 ``_validate_and_cast``：拒绝 NaN / ±Inf / 零除数 / 负上限等非法值。
* ``reset_defaults()`` 同样会广播 ``_propagate_update`` 与监听器回调，避免重置后
  运行时子系统仍持有旧参数。
"""
from __future__ import annotations

import ast
import json
import logging
import math
import numbers
import threading
import weakref
from dataclasses import MISSING, fields, is_dataclass, replace
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple, Union, get_args, get_origin, get_type_hints

from core.settings import GLOBAL_SETTINGS, GameSettings

try:  # Python 3.10+ 的 X | Y 联合类型
    from types import UnionType as _UnionType  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - 低版本解释器
    _UnionType = None  # type: ignore[assignment]

_UNION_ORIGINS: Tuple[Any, ...] = (Union, _UnionType) if _UnionType is not None else (Union,)

logger = logging.getLogger("SettingsAdapter")

_STR_TYPES = {"bool": bool, "boolean": bool, "int": int, "integer": int, "float": float, "double": float,
              "str": str, "string": str, "tuple": tuple, "list": list, "frozenset": frozenset, "set": set, "dict": dict}

_TRUE_TOKENS = frozenset({"true", "1", "yes", "y", "t", "on"})
_FALSE_TOKENS = frozenset({"false", "0", "no", "n", "f", "off"})

#: 名称里带这些词根的参数不允许为 0（作为除数/分母使用）。
_NONZERO_NAME_TOKENS = ("divisor", "denominator", "divisor_", "_divisor")
#: 名称以这些前缀/后缀结尾的参数为「上限」，不允许负数。
_NONNEG_PREFIXES = ("max_", "capacity_", "default_capacity", "whitelist_max")
_NONNEG_SUFFIXES = ("_max", "_limit", "_cap", "_capacity", "_count", "_ms", "_size", "_slots", "_fps",
                    "_threads", "_steps", "_clicks", "_divisor", "_m", "_ef_search", "_ef_construction")
#: 整型参数的合理绝对值上限，防止 OCR/前端脏数据写入天文数字。
_INT_ABS_LIMIT = 10 ** 9


# ---------------------------------------------------------------------------
# 共享状态（按 id(settings_instance) 归一）
# ---------------------------------------------------------------------------
class _AdapterSharedState:
    """同一个 settings 实例共享的锁与订阅表。"""

    __slots__ = ("lock", "policy_engines", "runners", "listeners")

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.policy_engines: List[Any] = []
        self.runners: List[Any] = []
        self.listeners: List[Callable[[str, str, Any], None]] = []


_SHARED_STATE_LOCK = threading.Lock()
_SHARED_STATES: Dict[int, Tuple[Any, _AdapterSharedState]] = {}
_SHARED_STATE_COMPACT_THRESHOLD = 64


class _ConstantRef:
    """不支持 weakref 的 settings 实例的强引用兜底（保证同一对象判定稳定）。"""

    __slots__ = ("_obj",)

    def __init__(self, obj: Any) -> None:
        self._obj = obj

    def __call__(self) -> Any:
        return self._obj


def _make_ref(settings_instance: Any) -> Any:
    try:
        return weakref.ref(settings_instance)
    except TypeError:
        return _ConstantRef(settings_instance)


def _shared_state_for(settings_instance: Any) -> _AdapterSharedState:
    """按对象身份取（必要时创建）共享锁与订阅表；id 复用时用弱引用身份校验兜底。"""
    key = id(settings_instance)
    with _SHARED_STATE_LOCK:
        entry = _SHARED_STATES.get(key)
        if entry is not None and entry[0]() is settings_instance:
            return entry[1]
        state = _AdapterSharedState()
        _SHARED_STATES[key] = (_make_ref(settings_instance), state)
        if len(_SHARED_STATES) > _SHARED_STATE_COMPACT_THRESHOLD:
            for dead_key in [k for k, (ref, _s) in _SHARED_STATES.items() if ref() is None]:
                _SHARED_STATES.pop(dead_key, None)
        return state


# ---------------------------------------------------------------------------
# 类型转换 + 数值校验
# ---------------------------------------------------------------------------
def _resolve_annotation(target_type: Any) -> Any:
    if isinstance(target_type, str):
        clean = target_type.strip().lower()
        for token, resolved in _STR_TYPES.items():
            matched = (token in clean) if token in ("tuple", "list", "frozenset", "set", "dict") else (clean == token)
            if matched:
                return resolved
    return target_type


def _parse_sequence_text(text: str) -> Any:
    """把字符串解析成序列：依次尝试 JSON / Python 字面量 / 逗号分隔。"""
    clean = text.strip()
    if not clean:
        return []
    candidates = [clean]
    if clean.startswith("(") and clean.endswith(")"):
        candidates.append("[" + clean[1:-1] + "]")
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception:
            pass
    for candidate in candidates:
        try:
            return ast.literal_eval(candidate)
        except Exception:
            pass
    return [x.strip() for x in clean.replace("，", ",").split(",") if x.strip()]


def _as_items(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        parsed = _parse_sequence_text(value)
        return list(parsed) if isinstance(parsed, (list, tuple, set, frozenset)) else [parsed]
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    return [value]


def _cast_value_to_type(target_type: Any, value: Any) -> Any:
    """把外部输入（多为字符串）自适应转换为目标注解类型；无法识别时原样返回。"""
    if target_type is Any or target_type is None:
        return value
    target_type = _resolve_annotation(target_type)
    origin = get_origin(target_type)

    if origin is not None and origin in _UNION_ORIGINS:
        args = [a for a in get_args(target_type) if a is not type(None)]
        if not args:
            return value
        if len(args) == 1:
            return _cast_value_to_type(args[0], value)
        if value is None:
            return None
        for arg in args:
            try:
                return _cast_value_to_type(arg, value)
            except Exception:
                continue
        return value

    if origin is tuple or target_type in (tuple, Tuple):
        items = _as_items(value)
        args = get_args(target_type) or ()
        if not args:
            return tuple(items)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_cast_value_to_type(args[0], item) for item in items)
        if any(arg is Ellipsis for arg in args):
            elem = next((a for a in args if a is not Ellipsis), Any)
            return tuple(_cast_value_to_type(elem, item) for item in items)
        if len(args) != len(items):
            raise ValueError(f"期望长度为 {len(args)} 的元组，实际收到 {len(items)} 项: {value!r}")
        return tuple(_cast_value_to_type(arg, item) for arg, item in zip(args, items))

    if origin in (list, List) or target_type in (list, List):
        args = get_args(target_type) or ()
        items = _as_items(value)
        return [_cast_value_to_type(args[0], item) for item in items] if args else items

    if origin in (set, Set, frozenset, FrozenSet) or target_type in (set, Set, frozenset, FrozenSet):
        is_frozen = origin in (frozenset, FrozenSet) or target_type in (frozenset, FrozenSet)
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except Exception:
                parsed = _parse_sequence_text(value)
            items = list(parsed) if isinstance(parsed, (list, tuple, set, frozenset)) else [parsed]
        else:
            items = _as_items(value)
        cls = frozenset if is_frozen else set
        args = get_args(target_type) or ()
        return cls(_cast_value_to_type(args[0], item) for item in items) if args else cls(items)

    if origin in (dict, Dict) or target_type in (dict, Dict):
        if isinstance(value, str):
            parsed = json.loads(value)
        else:
            parsed = dict(value)
        if not isinstance(parsed, dict):
            raise ValueError(f"期望 dict，实际收到 {type(parsed).__name__}")
        return parsed

    if target_type is bool:
        if isinstance(value, str):
            token = value.strip().lower()
            if token in _TRUE_TOKENS:
                return True
            if token in _FALSE_TOKENS:
                return False
            raise ValueError(f"无法把字符串 {value!r} 解析为 bool")
        if isinstance(value, numbers.Real):
            return bool(value)
        return bool(value)

    if target_type is int:
        # bool 是 int 的子类：显式区分，避免 True/False 被当成任意整数写入配置
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, str):
            return int(round(float(value.strip())))
        if isinstance(value, numbers.Integral):
            return int(value)
        if isinstance(value, numbers.Real):
            return int(round(float(value)))
        return int(value)

    if target_type is float:
        if isinstance(value, bool):
            return float(int(value))
        return float(value.strip() if isinstance(value, str) else value)

    if target_type is str:
        return str(value)
    return value


def _is_upper_bound_name(name: str) -> bool:
    low = name.strip().lower()
    return low.startswith(_NONNEG_PREFIXES) or low.endswith(_NONNEG_SUFFIXES)


def _validate_numeric_value(category: str, param: str, value: Any) -> None:
    """数值范围/有限性校验；非法值抛 ValueError（由调用方拒绝本次写入）。"""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"参数 {category}.{param} 拒绝 NaN/Inf 非有限值: {value!r}")
        name_low = param.strip().lower()
        if any(token in name_low for token in _NONZERO_NAME_TOKENS) and number == 0:
            raise ValueError(f"参数 {category}.{param} 作为除数/分母不可为 0")
        if _is_upper_bound_name(param) and number < 0:
            raise ValueError(f"参数 {category}.{param} 是上限/容量类参数，不可为负数: {value!r}")
        if isinstance(value, numbers.Integral) and abs(int(value)) > _INT_ABS_LIMIT:
            raise ValueError(f"参数 {category}.{param} 超出合理整数范围: {value!r}")
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _validate_numeric_value(category, param, item)
        return
    if isinstance(value, (set, frozenset)):
        for item in value:
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                _validate_numeric_value(category, param, item)
        return
    if isinstance(value, dict):
        for item in value.values():
            if isinstance(item, (tuple, list)):
                for sub in item:
                    _validate_numeric_value(category, param, sub)
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                _validate_numeric_value(category, param, item)


class SettingsAdapter:
    """无 PyQt 依赖的线程安全配置适配器（分类映射与默认工厂全部由 GameSettings 反射派生）。"""

    CATEGORY_MAP: Dict[str, str] = {f.name: f.name for f in fields(GameSettings)}
    DEFAULT_FACTORIES: Dict[str, Callable[[], Any]] = {
        f.name: f.default_factory for f in fields(GameSettings) if f.default_factory is not MISSING}  # type: ignore[misc]
    _HINT_CACHE: Dict[type, Dict[str, Any]] = {}
    _HINT_CACHE_LOCK = threading.Lock()

    def __init__(self, settings_instance: Any = GLOBAL_SETTINGS) -> None:
        self.settings = settings_instance
        for attr_name, factory in self.DEFAULT_FACTORIES.items():
            if not hasattr(self.settings, attr_name):
                setattr(self.settings, attr_name, factory())
        # 同一个 settings 实例共享同一把锁与同一份订阅表（按 id(settings_instance) 归一）
        shared = _shared_state_for(self.settings)
        self._shared_state = shared
        self._lock = shared.lock
        self._policy_engines: List[Any] = shared.policy_engines
        self._runners: List[Any] = shared.runners
        self._listeners: List[Callable[[str, str, Any], None]] = shared.listeners

    # ---------------- 订阅表 ----------------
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
        with self._lock:
            if runner is not None and runner not in self._runners:
                self._runners.append(runner)
            pe = getattr(runner, "policy_engine", None) if runner is not None else None
            if pe is not None and pe not in self._policy_engines:
                self._policy_engines.append(pe)

    def unregister_runner(self, runner: Any) -> None:
        self._unregister("_runners", runner)

    def add_listener(self, listener: Callable[[str, str, Any], None]) -> None:
        self._register("_listeners", listener)

    def remove_listener(self, listener: Callable[[str, str, Any], None]) -> None:
        self._unregister("_listeners", listener)

    # ---------------- 读取 ----------------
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

    def _field_types(self, obj: Any) -> Dict[str, Any]:
        cls = type(obj)
        cached = self._HINT_CACHE.get(cls)
        if cached is not None:
            return cached
        hints: Dict[str, Any] = {}
        try:
            hints = dict(get_type_hints(cls))
        except Exception:
            hints = {}
        with self._HINT_CACHE_LOCK:
            self._HINT_CACHE[cls] = hints
        return hints

    def _prepare_value(self, cat_key: str, current_obj: Any, param: str, value: Any) -> Any:
        field_dict = {f.name: f for f in fields(current_obj)}
        target_type = self._field_types(current_obj).get(param, field_dict[param].type)
        converted = _cast_value_to_type(target_type, value)
        _validate_numeric_value(cat_key, param, converted)
        return converted

    def validate_setting(self, category: str, param: str, value: Any) -> Tuple[bool, str]:
        """只读校验（不写入）：返回 (是否合法, 失败原因)。"""
        with self._lock:
            try:
                cat_key = self._resolve_category(category)
                current_obj = getattr(self.settings, cat_key)
                if param not in {f.name for f in fields(current_obj)}:
                    return False, f"分类 '{category}' 中不存在参数 '{param}'"
                self._prepare_value(cat_key, current_obj, param, value)
                return True, ""
            except Exception as exc:
                return False, str(exc)

    # ---------------- 写入 + 广播 ----------------
    def _sync_internal_and_snapshot_locked(
        self, category: str, param: str, value: Any
    ) -> Tuple[List[Any], List[Callable[[str, str, Any], None]], bool]:
        """Sync internal state and snapshot external targets while holding self._lock."""
        for runner in list(self._runners):
            try:
                pe = getattr(runner, "policy_engine", None)
                if pe is not None and pe not in self._policy_engines:
                    self._policy_engines.append(pe)
            except Exception:
                continue

        if category == "season":
            try:
                equipment = getattr(self.settings, "equipment", None)
                if equipment and hasattr(equipment, "ignored_tool_items"):
                    current_ignored = set(equipment.ignored_tool_items)
                    from core.settings import CZBS_TOOL_TOKENS, YJL_TOOL_TOKENS
                    tokens = set(CZBS_TOOL_TOKENS) if param == "czbs" else (
                        set(YJL_TOOL_TOKENS) if param == "yjl" else set())
                    if tokens:
                        if value:
                            current_ignored.difference_update(tokens)
                        else:
                            current_ignored.update(tokens)
                        setattr(self.settings, "equipment", replace(equipment, ignored_tool_items=frozenset(current_ignored)))
            except Exception as exc:
                logger.debug("Failed to sync ignored_tool_items [%s.%s]: %s", category, param, exc)

        return list(self._policy_engines), list(self._listeners), (category == "capture" and param == "capture_backend")

    def _dispatch_external_update(
        self,
        category: str,
        param: str,
        value: Any,
        policy_engines: List[Any],
        listeners: List[Callable[[str, str, Any], None]],
        restart_capture: bool,
    ) -> None:
        """Dispatch updates to policy engines, capture backend, and listeners without holding self._lock."""
        if category == "bench":
            for pe in policy_engines:
                try:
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
                except Exception as exc:
                    logger.debug("Failed to propagate setting to policy engine [%s.%s]: %s", category, param, exc)

        if restart_capture:
            try:
                import core.infra.capture as cap_mod

                shared_cap = getattr(cap_mod, "_SHARED_CAPTURE_INSTANCE", None)
                if shared_cap is not None:
                    shared_cap.set_capture_backend(None, restart_if_running=True)
            except Exception as exc:
                logger.debug("Failed to restart capture backend: %s", exc)

        for listener in listeners:
            try:
                listener(category, param, value)
            except Exception as exc:
                logger.warning("Settings listener execution failed [%s.%s]: %s", category, param, exc)

    def update_setting(self, category: str, param: str, value: Any) -> bool:
        """原子替换某分类下的单个参数并广播（失败仅记录日志并返回 False）。"""
        with self._lock:
            try:
                cat_key = self._resolve_category(category)
                current_obj = getattr(self.settings, cat_key)
            except KeyError as exc:
                logger.error("更新参数失败 [%s.%s]: %s", category, param, exc)
                return False
            if param not in {f.name for f in fields(current_obj)}:
                logger.error("更新参数失败 [%s.%s]: 参数不存在", cat_key, param)
                return False
            try:
                converted_value = self._prepare_value(cat_key, current_obj, param, value)
                setattr(self.settings, cat_key, replace(current_obj, **{param: converted_value}))
            except Exception as e:
                logger.error("更新参数失败 [%s.%s=%s]: %s", cat_key, param, value, e)
                return False
            policy_engines, listeners, restart_capture = self._sync_internal_and_snapshot_locked(
                cat_key, param, converted_value
            )
        self._dispatch_external_update(cat_key, param, converted_value, policy_engines, listeners, restart_capture)
        return True

    def _notify_update(self, category: str, param: str, value: Any) -> None:
        """Sync runtime subsystems and broadcast to listeners without holding self._lock."""
        with self._lock:
            policy_engines, listeners, restart_capture = self._sync_internal_and_snapshot_locked(category, param, value)
        self._dispatch_external_update(category, param, value, policy_engines, listeners, restart_capture)

    def _propagate_update(self, category: str, param: str, value: Any) -> None:
        """Propagate setting change to registered policy engines and runtime subsystems."""
        with self._lock:
            policy_engines, _, restart_capture = self._sync_internal_and_snapshot_locked(category, param, value)
        self._dispatch_external_update(category, param, value, policy_engines, [], restart_capture)

    # ---------------- 导出 / 重置 ----------------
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
        """重置为默认值，并对每一项补齐 _propagate_update 与监听器广播。"""
        pending: List[Tuple[str, str, Any, List[Any], List[Callable[[str, str, Any], None]], bool]] = []
        with self._lock:
            targets = [self._resolve_category(category)] if category else list(self.DEFAULT_FACTORIES.keys())
            for cat_key in targets:
                factory = self.DEFAULT_FACTORIES.get(cat_key)
                if factory is None:
                    continue
                fresh = factory()
                setattr(self.settings, cat_key, fresh)
                for f in fields(fresh):
                    val = getattr(fresh, f.name)
                    pe_list, listeners, restart_cap = self._sync_internal_and_snapshot_locked(cat_key, f.name, val)
                    pending.append((cat_key, f.name, val, pe_list, listeners, restart_cap))
        for cat_key, param, val, pe_list, listeners, restart_cap in pending:
            try:
                self._dispatch_external_update(cat_key, param, val, pe_list, listeners, restart_cap)
            except Exception as exc:
                logger.debug("Failed to broadcast after reset_defaults [%s.%s]: %s", cat_key, param, exc)


__all__ = ["SettingsAdapter", "_cast_value_to_type", "_validate_numeric_value"]
