# -*- coding: utf-8 -*-
"""
core/infra - 基础设施与操作系统交互底座
汇聚配置管理、系统权限、屏幕抓取、窗口几何与模拟输入执行。
"""
from core.infra.config import (
    get_project_root,
    get_data_dir,
    get_captures_dir,
    get_gallery_dir,
    get_venv_python,
    get_yolo_home,
    get_yolo_weights,
)
from core.infra.elevation import (
    is_admin,
    request_elevation,
    ensure_system_context,
)
from core.infra.geometry import (
    WindowGeometry,
    CoordinateTransformer,
    UILayoutAnchors,
    get_anchor_pos,
)
from core.infra.capture import (
    StarRailCapture,
    get_shared_capture,
)
from core.infra.action import (
    ActionID,
    ActionExecutor,
    ClickMode,
    EmergencyAbortException,
)

__all__ = [
    "get_project_root",
    "get_data_dir",
    "get_captures_dir",
    "get_gallery_dir",
    "get_venv_python",
    "get_yolo_home",
    "get_yolo_weights",
    "is_admin",
    "request_elevation",
    "ensure_system_context",
    "WindowGeometry",
    "CoordinateTransformer",
    "UILayoutAnchors",
    "get_anchor_pos",
    "StarRailCapture",
    "get_shared_capture",
    "ActionID",
    "ActionExecutor",
    "ClickMode",
    "EmergencyAbortException",
]
