"""api/routers/season.py - 赛季只读静态资产接口"""
from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/v1/season", tags=["season"])


@router.get("/catalog")
def get_season_catalog(request: Request):
    """获取当前激活赛季的只读角色与羁绊目录"""
    return request.app.state.ctx.season_service.get_catalog().model_dump()