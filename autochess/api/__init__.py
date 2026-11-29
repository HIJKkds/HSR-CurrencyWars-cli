# -*- coding: utf-8 -*-
"""
api - 货币战争桌面端无 GUI 依赖后端服务层 (FastAPI + WebSocket)

设计原则：
- 彻底与 PyQt6 解耦，复用 core/ 决策、感知与赛季资产模块；
- 通过版本化 REST (/api/v1/*) 与主题事件总线 (/ws/events) 保持高扩展性；
- 支持外部扩展模块动态挂载路由 (register_extension_router)。
"""

from api.server import create_app, register_extension_router

__all__ = ["create_app", "register_extension_router"]
