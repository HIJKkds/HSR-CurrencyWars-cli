"""api/routers/season.py - 赛季资产、高费留牌与投资权重接口"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from api.schemas import AliasUpsertRequest, WeightUpdateRequest, WishlistUpdateRequest

router = APIRouter(prefix="/api/v1/season", tags=["season"])


@router.get("/catalog")
def get_season_catalog(request: Request):
    """获取当前激活赛季的全部角色、羁绊、高费留牌与投资权重"""
    return request.app.state.ctx.season_service.get_catalog().model_dump()


@router.get("/wishlist")
def get_wishlist(request: Request):
    return {"heroes": request.app.state.ctx.season_service.get_wishlist()}


@router.put("/wishlist")
def update_wishlist(request: Request, body: WishlistUpdateRequest):
    return {"heroes": request.app.state.ctx.season_service.update_wishlist(body.heroes)}


@router.patch("/weights")
def update_weights(request: Request, body: WeightUpdateRequest):
    try: return {"kind": body.kind, "items": [i.model_dump() for i in request.app.state.ctx.season_service.update_weights(body.kind, body.updates)]}
    except Exception as e: raise HTTPException(status_code=400, detail={"code": "WEIGHT_UPDATE_FAILED", "message": str(e)})


@router.get("/aliases")
def get_aliases(request: Request):
    return {"aliases": request.app.state.ctx.season_service.get_aliases()}


@router.put("/aliases")
def upsert_alias(request: Request, body: AliasUpsertRequest):
    """新增/修改一条简称映射；请求体由 Pydantic 校验（空值/超长一律 422）"""
    try: return {"aliases": request.app.state.ctx.season_service.upsert_alias(body.alias, body.target)}
    except Exception as e: raise HTTPException(status_code=400, detail={"code": "ALIAS_UPDATE_FAILED", "message": str(e)})


@router.delete("/aliases/{alias}")
def delete_alias(request: Request, alias: str):
    return {"aliases": request.app.state.ctx.season_service.delete_alias(alias)}