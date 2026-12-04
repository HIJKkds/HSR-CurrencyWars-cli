"""api/routers/tools.py - 对局道具开关、阵容码编解码、战报导出接口"""
from __future__ import annotations

from typing import Dict

from fastapi import APIRouter, HTTPException, Request

from api.engine_service import EmptyLineupError, LineupCodecError
from api.schemas import LineupCodeRequest

router = APIRouter(prefix="/api/v1/tools", tags=["tools"])


@router.get("/switches")
def get_tool_switches(request: Request):
    return request.app.state.ctx.preferences_service.get_tools().model_dump()


@router.patch("/switches")
def update_tool_switches(request: Request, patch: Dict[str, bool]):
    return request.app.state.ctx.preferences_service.update_tools(patch).model_dump()


@router.post("/lineup/encode")
def encode_lineup(request: Request, body: LineupCodeRequest = LineupCodeRequest()):
    """编码阵容码；无在场角色时诚实返回 409。"""
    try:
        return request.app.state.ctx.engine_service.encode_lineup(body.heroes)
    except EmptyLineupError as exc:
        raise HTTPException(status_code=409, detail={"code": "EMPTY_LINEUP", "message": str(exc)})
    except LineupCodecError as exc:
        raise HTTPException(status_code=400, detail={"code": "LINEUP_ENCODE_FAILED", "message": str(exc)})


@router.post("/lineup/decode")
def decode_lineup(request: Request, body: LineupCodeRequest):
    try: return request.app.state.ctx.engine_service.decode_lineup(body.code or "")
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "INVALID_LINEUP_CODE", "message": str(e)})


@router.post("/report/export")
def export_report(request: Request, fmt: str = "both"):
    """导出战报：`ok`/`exists` 仅在本次实际写盘成功时为 True。"""
    return request.app.state.ctx.engine_service.export_report(fmt=fmt if fmt in ("html", "json", "both") else "both")