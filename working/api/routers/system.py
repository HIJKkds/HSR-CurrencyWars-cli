# -*- coding: utf-8 -*-
"""
api/routers/system.py - 系统健康检查、游戏启动前置检测、扩展模块注册表
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
import os
from pathlib import Path
import subprocess
import sys

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/health")
def health(request: Request):
    ctx = request.app.state.ctx
    return {
        "ok": True,
        "service": "currency-war-desktop-api",
        "version": "1.0.0",
        "game_detected": ctx.game_detector.latest.detected,
    }


@router.get("/game-status")
def get_game_status(request: Request, refresh: bool = False):
    """查询《崩坏：星穹铁道》是否已启动；refresh=true 触发立即重检"""
    ctx = request.app.state.ctx
    status = ctx.game_detector.detect(emit_if_changed=True) if refresh else ctx.game_detector.latest
    if status.checked_at == 0.0:
        status = ctx.game_detector.detect(emit_if_changed=True)
    return status.model_dump()


@router.post("/game-status/recheck")
def recheck_game_status(request: Request):
    """手动触发一次《崩坏：星穹铁道》进程与窗口重检"""
    ctx = request.app.state.ctx
    status = ctx.game_detector.detect(emit_if_changed=True)
    ctx.event_bus.publish("engine.status", ctx.engine_service.get_engine_status().model_dump())
    return status.model_dump()


@router.get("/extensions")
def list_extensions(request: Request):
    """返回已注册的后端扩展模块列表，供前端动态发现"""
    ctx = request.app.state.ctx
    return {"extensions": [m.model_dump() for m in ctx.extensions]}


@router.post("/open-dir")
def open_directory(request: Request, target: str = "snapshots"):
    """安全打开白名单内的本地目录（captures / snapshots / reports）"""
    ctx = request.app.state.ctx
    root = ctx.engine_service.project_root
    allowed = {
        "captures": root / "captures",
        "snapshots": root / "captures" / "snapshots",
        "reports": root / "captures",
    }
    if target not in allowed:
        raise HTTPException(status_code=400, detail={"code": "INVALID_DIR", "message": f"不支持的目录标识: {target}"})
    path: Path = allowed[target]
    path.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as e:
        raise HTTPException(status_code=500, detail={"code": "OPEN_DIR_FAILED", "message": str(e)})
    return {"ok": True, "path": str(path)}
