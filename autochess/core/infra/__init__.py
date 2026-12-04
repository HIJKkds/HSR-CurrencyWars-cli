# -*- coding: utf-8 -*-
"""core/infra - 基础设施与操作系统交互底座

配置 / 权限 / 屏幕捕获 / 窗口几何 / 模拟输入 / 原子写盘 等底座原语。
本包导出全部惰性化：`from core.infra import X` 只在首次访问时导入对应子模块，
避免包导入即拉起 cv2 / Win32 / ONNX 等重负载依赖。
"""
from __future__ import annotations

import importlib
from typing import Any, Dict

_EXPORTS: Dict[str, str] = {
    # 路径配置
    "get_project_root": "core.infra.config",
    "get_data_dir": "core.infra.config",
    "get_captures_dir": "core.infra.config",
    "get_gallery_dir": "core.infra.config",
    "get_venv_python": "core.infra.config",
    "get_yolo_home": "core.infra.config",
    "get_yolo_weights": "core.infra.config",
    # 权限 / DPI / 交互桌面
    "is_admin": "core.infra.elevation",
    "request_elevation": "core.infra.elevation",
    "ensure_system_context": "core.infra.elevation",
    # 窗口几何与坐标变换
    "WindowGeometry": "core.infra.geometry",
    "CoordinateTransformer": "core.infra.geometry",
    "UILayoutAnchors": "core.infra.geometry",
    "get_anchor_pos": "core.infra.geometry",
    # 屏幕捕获
    "StarRailCapture": "core.infra.capture",
    "get_shared_capture": "core.infra.capture",
    # 模拟输入
    "ActionID": "core.infra.action",
    "ActionExecutor": "core.infra.action",
    "ClickMode": "core.infra.action",
    "EmergencyAbortException": "core.infra.action",
    # 原生数据面（可选加速层，缺失时调用方自行回退纯 Python）
    "DEFAULT_PIPE_NAME": "core.infra.native_client",
    "PROTOCOL_VERSION": "core.infra.native_client",
    "NativeDataPlaneError": "core.infra.native_client",
    "NativeDataPlaneUnavailable": "core.infra.native_client",
    "NativeDataPlaneClient": "core.infra.native_client",
    "NativeResponse": "core.infra.native_client",
    "FrameImage": "core.infra.native_client",
    "encode_request": "core.infra.native_client",
    "decode_request": "core.infra.native_client",
    "decode_response": "core.infra.native_client",
    "next_request_id": "core.infra.native_client",
    "get_client": "core.infra.native_client",
    "probe": "core.infra.native_client",
}


def __getattr__(name: str) -> Any:
    """惰性解析并缓存子模块导出（PEP 562）。"""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals()) + list(_EXPORTS))


__all__ = sorted(_EXPORTS)