# -*- coding: utf-8 -*-
"""
api/routers/engine.py - 对局引擎生命周期控制、状态快照、日志流与实时预览图接口
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response

from api.engine_service import GameNotRunningError
from api.schemas import EngineStartRequest, LocalImageTestRequest

router = APIRouter(prefix="/api/v1/engine", tags=["engine"])


@router.get("/status")
def get_status(request: Request):
    ctx = request.app.state.ctx
    return ctx.engine_service.get_engine_status().model_dump()


@router.get("/state")
def get_state(request: Request):
    ctx = request.app.state.ctx
    return ctx.engine_service.get_match_state().model_dump()


@router.get("/lineup-model")
def get_lineup_model_status(request: Request):
    """返回当前统一阵容推理模型（ONNX + 官方三阶段攻略库）的实时状态、验证指标与激活攻略摘要。"""
    ctx = request.app.state.ctx
    runner = getattr(ctx.engine_service, "_runner", None)
    pe = getattr(runner, "policy_engine", None) if runner is not None else None
    if pe is None:
        from core.decision.currency_war_policy import CurrencyWarPolicyEngine

        pe = CurrencyWarPolicyEngine()
    scorer = getattr(pe, "lineup_model_scorer", None)
    available = bool(scorer is not None and getattr(scorer, "is_available", False))
    meta = dict(getattr(scorer, "_meta", None) or {}) if scorer is not None else {}
    guides_count = len(getattr(scorer, "_guides", None) or ()) if scorer is not None else 0
    from core.decision.boss_counter import evaluate_match_boss_plan

    boss_plan = evaluate_match_boss_plan(current_plane=0)
    return {
        "available": available,
        "guides_count": guides_count,
        "model_type": meta.get("model_type", ""),
        "exported_at": meta.get("exported_at", ""),
        "val_metrics": meta.get("val_metrics", {}),
        "main_bond": getattr(pe, "main_bond", ""),
        "support_bond": getattr(pe, "support_bond", ""),
        "support_bonds": list(pe.get_active_support_bonds()) if hasattr(pe, "get_active_support_bonds") else [],
        "active_guide_summary": dict(getattr(pe, "active_guide_summary", None) or {}),
        "lineup_commitment": (
            dict(pe.get_lineup_commitment_snapshot())
            if hasattr(pe, "get_lineup_commitment_snapshot")
            else {}
        ),
        "boss_counter_plan": boss_plan.to_summary_dict(),
    }


@router.get("/logs")
def get_logs(request: Request, limit: int = 100):
    ctx = request.app.state.ctx
    return {"logs": [e.model_dump() for e in ctx.engine_service.get_logs(limit=limit)]}


@router.post("/start")
def start_engine(request: Request, body: EngineStartRequest = EngineStartRequest()):
    ctx = request.app.state.ctx
    try:
        return ctx.engine_service.start(dry_run=body.dry_run).model_dump()
    except GameNotRunningError as e:
        raise HTTPException(
            status_code=409,
            detail={"code": "GAME_NOT_RUNNING", "message": str(e)},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail={"code": "ENGINE_START_FAILED", "message": str(e)})


@router.post("/pause")
def pause_engine(request: Request):
    ctx = request.app.state.ctx
    return ctx.engine_service.pause().model_dump()


@router.post("/resume")
def resume_engine(request: Request):
    ctx = request.app.state.ctx
    try:
        return ctx.engine_service.resume().model_dump()
    except GameNotRunningError as e:
        raise HTTPException(
            status_code=409,
            detail={"code": "GAME_NOT_RUNNING", "message": str(e)},
        )


@router.post("/stop")
def stop_engine(request: Request):
    ctx = request.app.state.ctx
    return ctx.engine_service.stop().model_dump()


@router.post("/abort")
def abort_engine(request: Request):
    ctx = request.app.state.ctx
    return ctx.engine_service.emergency_abort().model_dump()


@router.post("/capture")
def capture_once(request: Request):
    ctx = request.app.state.ctx
    try:
        return ctx.engine_service.capture_once()
    except GameNotRunningError as e:
        raise HTTPException(
            status_code=409,
            detail={"code": "GAME_NOT_RUNNING", "message": str(e)},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail={"code": "CAPTURE_FAILED", "message": str(e)})


@router.post("/step")
def step_once(request: Request):
    ctx = request.app.state.ctx
    try:
        return ctx.engine_service.step_once()
    except GameNotRunningError as e:
        raise HTTPException(
            status_code=409,
            detail={"code": "GAME_NOT_RUNNING", "message": str(e)},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail={"code": "STEP_FAILED", "message": str(e)})


@router.post("/save-snapshot")
def save_snapshot(request: Request):
    ctx = request.app.state.ctx
    try:
        return ctx.engine_service.save_snapshot()
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "SAVE_SNAPSHOT_FAILED", "message": str(e)})


@router.post("/test-image")
def test_local_image(request: Request, body: LocalImageTestRequest):
    ctx = request.app.state.ctx
    try:
        return ctx.engine_service.test_local_image(body.image_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail={"code": "FILE_NOT_FOUND", "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "IMAGE_TEST_FAILED", "message": str(e)})


@router.post("/test-image-upload")
async def test_uploaded_image(request: Request, filename: str = "upload.png"):
    ctx = request.app.state.ctx
    raw = await request.body()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail={"code": "PAYLOAD_TOO_LARGE", "message": "图片超过 15MB 限制"})
    try:
        return ctx.engine_service.test_image_bytes(raw, filename=filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "IMAGE_TEST_FAILED", "message": str(e)})


@router.get("/preview.jpg")
def get_preview_image(request: Request):
    ctx = request.app.state.ctx
    raw, ts = ctx.engine_service.get_preview_bytes()
    if raw is None:
        return Response(status_code=204)
    return Response(
        content=raw,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Preview-Timestamp": str(ts),
        },
    )
