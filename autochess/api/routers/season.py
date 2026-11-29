# -*- coding: utf-8 -*-
"""
api/routers/season.py - 赛季资产（当前 Season 2 入画奇航）、高费留牌与投资权重接口
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from api.schemas import WeightUpdateRequest, WishlistUpdateRequest

router = APIRouter(prefix="/api/v1/season", tags=["season"])


@router.get("/catalog")
def get_season_catalog(request: Request):
    """获取当前激活赛季的全部角色、羁绊、高费留牌与投资环境/策略权重"""
    ctx = request.app.state.ctx
    return ctx.season_service.get_catalog().model_dump()


@router.get("/wishlist")
def get_wishlist(request: Request):
    ctx = request.app.state.ctx
    return {"heroes": ctx.season_service.get_wishlist()}


@router.put("/wishlist")
def update_wishlist(request: Request, body: WishlistUpdateRequest):
    ctx = request.app.state.ctx
    saved = ctx.season_service.update_wishlist(body.heroes)
    return {"heroes": saved}


@router.patch("/weights")
def update_weights(request: Request, body: WeightUpdateRequest):
    ctx = request.app.state.ctx
    try:
        items = ctx.season_service.update_weights(body.kind, body.updates)
        return {"kind": body.kind, "items": [i.model_dump() for i in items]}
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "WEIGHT_UPDATE_FAILED", "message": str(e)})


@router.get("/aliases")
def get_aliases(request: Request):
    ctx = request.app.state.ctx
    return {"aliases": ctx.season_service.get_aliases()}


@router.put("/aliases")
def upsert_alias(request: Request, body: dict):
    ctx = request.app.state.ctx
    try:
        aliases = ctx.season_service.upsert_alias(body.get("alias", ""), body.get("target", ""))
        return {"aliases": aliases}
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "ALIAS_UPDATE_FAILED", "message": str(e)})


@router.delete("/aliases/{alias}")
def delete_alias(request: Request, alias: str):
    ctx = request.app.state.ctx
    return {"aliases": ctx.season_service.delete_alias(alias)}
