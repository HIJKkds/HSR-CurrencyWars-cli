"""api/routers/preferences.py - 前台用户偏好设置接口"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request

from api.preferences_service import PreferencesValidationError
from api.schemas import UserPreferencesPatch

router = APIRouter(prefix="/api/v1/preferences", tags=["preferences"])


def _invalid(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail={"code": "INVALID_PREFERENCES", "message": str(exc)})


@router.get("")
def get_preferences(request: Request):
    return request.app.state.ctx.preferences_service.get_preferences().model_dump()


@router.patch("")
def update_preferences(request: Request, patch: UserPreferencesPatch):
    """增量更新前台偏好；非法取值统一返回标准 HTTP 422（绝不裸抛 500）。"""
    try:
        return request.app.state.ctx.preferences_service.update_preferences(
            patch.model_dump(exclude_unset=True, exclude_none=True)).model_dump()
    except (PreferencesValidationError, ValueError) as exc:
        raise _invalid(exc)


@router.get("/export")
def export_user_config(request: Request):
    """导出前台用户配置（仅包含界面偏好、道具开关与高费留牌）"""
    ctx = request.app.state.ctx
    return {"schema_version": "1.0", "preferences": ctx.preferences_service.get_preferences().model_dump(),
            "tools": ctx.preferences_service.get_tools().model_dump(), "wishlist": ctx.season_service.get_wishlist()}


@router.post("/import")
def import_user_config(request: Request, payload: Dict[str, Any]):
    """导入前台用户配置"""
    ctx = request.app.state.ctx
    try:
        if isinstance(payload.get("preferences"), dict):
            ctx.preferences_service.update_preferences(payload["preferences"])
    except PreferencesValidationError as exc:
        raise _invalid(exc)
    if isinstance(payload.get("tools"), dict): ctx.preferences_service.update_tools(payload["tools"])
    if isinstance(payload.get("wishlist"), list):
        ctx.season_service.update_wishlist([str(x) for x in payload["wishlist"]])
    return {"preferences": ctx.preferences_service.get_preferences().model_dump(),
            "tools": ctx.preferences_service.get_tools().model_dump(), "wishlist": ctx.season_service.get_wishlist()}


@router.post("/reset")
def reset_user_defaults(request: Request):
    """恢复前台偏好与道具开关为默认值"""
    return request.app.state.ctx.preferences_service.reset_defaults()