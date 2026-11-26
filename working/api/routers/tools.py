# -*- coding: utf-8 -*-
"""
api/routers/tools.py - 对局道具开关、阵容码编解码、战报导出接口
"""
from __future__ import annotations

from typing import Dict

from fastapi import APIRouter, HTTPException, Request

from api.schemas import LineupCodeRequest

router = APIRouter(prefix="/api/v1/tools", tags=["tools"])


@router.get("/switches")
def get_tool_switches(request: Request):
    ctx = request.app.state.ctx
    return ctx.preferences_service.get_tools().model_dump()


@router.patch("/switches")
def update_tool_switches(request: Request, patch: Dict[str, bool]):
    ctx = request.app.state.ctx
    return ctx.preferences_service.update_tools(patch).model_dump()


@router.post("/lineup/encode")
def encode_lineup(request: Request, body: LineupCodeRequest = LineupCodeRequest()):
    ctx = request.app.state.ctx
    return ctx.engine_service.encode_lineup(body.heroes)


@router.post("/lineup/decode")
def decode_lineup(request: Request, body: LineupCodeRequest):
    ctx = request.app.state.ctx
    try:
        return ctx.engine_service.decode_lineup(body.code or "")
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "INVALID_LINEUP_CODE", "message": str(e)})


@router.post("/report/export")
def export_report(request: Request, fmt: str = "both"):
    ctx = request.app.state.ctx
    clean_fmt = fmt if fmt in ("html", "json", "both") else "both"
    return ctx.engine_service.export_report(fmt=clean_fmt)
