# -*- coding: utf-8 -*-
"""
api/routers/preferences.py - 前台用户偏好设置接口（仅深浅色、悬浮窗、托盘、快捷键）
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/v1/preferences", tags=["preferences"])


@router.get("")
def get_preferences(request: Request):
    ctx = request.app.state.ctx
    return ctx.preferences_service.get_preferences().model_dump()


@router.patch("")
def update_preferences(request: Request, patch: Dict[str, Any]):
    ctx = request.app.state.ctx
    return ctx.preferences_service.update_preferences(patch).model_dump()


@router.get("/export")
def export_user_config(request: Request):
    """导出前台用户配置（仅包含界面偏好、道具开关与高费留牌）"""
    ctx = request.app.state.ctx
    return {
        "schema_version": "1.0",
        "preferences": ctx.preferences_service.get_preferences().model_dump(),
        "tools": ctx.preferences_service.get_tools().model_dump(),
        "wishlist": ctx.season_service.get_wishlist(),
    }


@router.post("/import")
def import_user_config(request: Request, payload: Dict[str, Any]):
    """导入前台用户配置"""
    ctx = request.app.state.ctx
    if isinstance(payload.get("preferences"), dict):
        ctx.preferences_service.update_preferences(payload["preferences"])
    if isinstance(payload.get("tools"), dict):
        ctx.preferences_service.update_tools(payload["tools"])
    if isinstance(payload.get("wishlist"), list):
        ctx.season_service.update_wishlist([str(x) for x in payload["wishlist"]])
    return {
        "preferences": ctx.preferences_service.get_preferences().model_dump(),
        "tools": ctx.preferences_service.get_tools().model_dump(),
        "wishlist": ctx.season_service.get_wishlist(),
    }


@router.post("/reset")
def reset_user_defaults(request: Request):
    """恢复前台偏好与道具开关为默认值"""
    ctx = request.app.state.ctx
    return ctx.preferences_service.reset_defaults()
