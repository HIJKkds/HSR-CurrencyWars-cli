"""api/routers/engine.py - 对局引擎生命周期控制、状态快照、日志流与实时预览图接口"""
from __future__ import annotations
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request, Response
from api.engine_service import AgentTakeoverActiveError, GameNotRunningError
from api.schemas import EngineStartRequest, LocalImageTestRequest

router = APIRouter(prefix="/api/v1/engine", tags=["engine"])
#: 上传图片硬上限（5MB）与分块读取块大小（64KB）：内存占用与上传体积解耦。
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 64 * 1024

def _project_root(request: Request) -> Path:
    root = getattr(request.app.state.ctx.engine_service, "project_root", None)
    return Path(str(root)).resolve() if root else Path(__file__).resolve().parents[3]

def _resolve_inside_project(request: Request, raw_path: str) -> Path:
    """把 image_path 解析为项目根内绝对路径；越界（路径穿越）一律 403。"""
    root = _project_root(request)
    raw = str(raw_path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail={"code": "INVALID_PARAMS", "message": "image_path 不能为空"})
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute(): candidate = root / candidate
    try: resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail={"code": "INVALID_PARAMS", "message": f"无法解析图片路径: {exc}"})
    if not resolved.is_relative_to(root):
        raise HTTPException(status_code=403, detail={"code": "path_outside_project",
                                                    "message": "image_path 必须位于项目根目录内（已阻断任意路径读取）"})
    return resolved

def _too_large(limit: int) -> HTTPException:
    return HTTPException(status_code=413, detail={"code": "PAYLOAD_TOO_LARGE",
                                                   "message": f"图片超过 {limit // (1024 * 1024)}MB 硬上限"})

async def _read_upload_limited(request: Request, limit: int = MAX_UPLOAD_BYTES) -> bytes:
    """分块读取上传体，超过 limit 立刻 413（不等待流结束，不整体驻留内存）。"""
    declared = request.headers.get("content-length")
    if declared is not None:
        try: declared_bytes = int(declared)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail={"code": "INVALID_PARAMS", "message": "非法 Content-Length 头"})
        if declared_bytes > limit: raise _too_large(limit)
    chunks, total = [], 0
    async for chunk in request.stream():
        if not chunk: continue
        total += len(chunk)
        if total > limit: raise _too_large(limit)
        chunks.append(chunk)
    return b"".join(chunks)

@router.get("/status")
def get_status(request: Request):
    return request.app.state.ctx.engine_service.get_engine_status().model_dump()

@router.get("/state")
def get_state(request: Request):
    return request.app.state.ctx.engine_service.get_match_state().model_dump()

@router.get("/lineup-model")
def get_lineup_model_status(request: Request):
    """返回统一阵容推理模型（ONNX + 官方三阶段攻略库）的实时状态、验证指标与激活攻略摘要。"""
    # 运行时复用 Runner 的 policy_engine；空闲态复用服务级缓存单例（ONNX 会话内存泄漏根因）
    pe = request.app.state.ctx.engine_service.get_readonly_policy_engine()
    scorer = getattr(pe, "lineup_model_scorer", None)
    available = bool(scorer is not None and getattr(scorer, "is_available", False))
    meta = dict(getattr(scorer, "_meta", None) or {}) if scorer is not None else {}
    from core.decision.boss_counter import evaluate_match_boss_plan
    return {
        "available": available,
        "guides_count": len(getattr(scorer, "_guides", None) or ()) if scorer is not None else 0,
        "model_type": meta.get("model_type", ""),
        "exported_at": meta.get("exported_at", ""),
        "val_metrics": meta.get("val_metrics", {}),
        "main_bond": getattr(pe, "main_bond", ""),
        "support_bond": getattr(pe, "support_bond", ""),
        "support_bonds": list(pe.get_active_support_bonds()) if hasattr(pe, "get_active_support_bonds") else [],
        "active_guide_summary": dict(getattr(pe, "active_guide_summary", None) or {}),
        "lineup_commitment": dict(pe.get_lineup_commitment_snapshot()) if hasattr(pe, "get_lineup_commitment_snapshot") else {},
        "boss_counter_plan": evaluate_match_boss_plan(current_plane=0).to_summary_dict(),
    }

@router.get("/logs")
def get_logs(request: Request, limit: int = 100):
    return {"logs": [e.model_dump() for e in request.app.state.ctx.engine_service.get_logs(limit=limit)]}

def _agent_busy(detail_code: str, exc: Exception) -> HTTPException:
    return HTTPException(status_code=409, detail={"code": detail_code, "message": str(exc)})

@router.get("/session")
def get_saved_session(request: Request):
    raw = request.app.state.ctx.engine_service.get_saved_session()
    if raw is None:
        return None
    try:
        from api.schemas import SavedMatchSession
        return SavedMatchSession.model_validate(raw).model_dump()
    except Exception:
        return raw


@router.delete("/session")
def delete_saved_session(request: Request):
    try:
        return request.app.state.ctx.engine_service.delete_saved_session()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail={"code": "ENGINE_ACTIVE", "message": str(e)})


@router.post("/start")
def start_engine(request: Request, body: EngineStartRequest = EngineStartRequest()):
    try: return request.app.state.ctx.engine_service.start(dry_run=body.dry_run, target_matches=body.target_matches, resume_session=body.resume_session).model_dump()
    except AgentTakeoverActiveError as e: raise _agent_busy("AGENT_TAKEOVER_ACTIVE", e)
    except GameNotRunningError as e: raise _agent_busy("GAME_NOT_RUNNING", e)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail={"code": "FAILSAFE_CURSOR_AT_CORNER", "message": str(e)})
    except Exception as e:
        raise HTTPException(status_code=500, detail={"code": "ENGINE_START_FAILED", "message": str(e)})

@router.post("/pause")
def pause_engine(request: Request):
    return request.app.state.ctx.engine_service.pause().model_dump()

@router.post("/resume")
def resume_engine(request: Request):
    try: return request.app.state.ctx.engine_service.resume().model_dump()
    except AgentTakeoverActiveError as e: raise _agent_busy("AGENT_TAKEOVER_ACTIVE", e)
    except GameNotRunningError as e: raise _agent_busy("GAME_NOT_RUNNING", e)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail={"code": "FAILSAFE_CURSOR_AT_CORNER", "message": str(e)})

@router.post("/stop")
def stop_engine(request: Request):
    return request.app.state.ctx.engine_service.stop().model_dump()

@router.post("/abort")
def abort_engine(request: Request):
    return request.app.state.ctx.engine_service.emergency_abort().model_dump()

@router.post("/capture")
def capture_once(request: Request):
    try: return request.app.state.ctx.engine_service.capture_once()
    except GameNotRunningError as e: raise _agent_busy("GAME_NOT_RUNNING", e)
    except Exception as e:
        raise HTTPException(status_code=500, detail={"code": "CAPTURE_FAILED", "message": str(e)})

@router.post("/save-snapshot")
def save_snapshot(request: Request):
    try: return request.app.state.ctx.engine_service.save_snapshot()
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "SAVE_SNAPSHOT_FAILED", "message": str(e)})

@router.post("/test-image")
def test_local_image(request: Request, body: LocalImageTestRequest):
    target = _resolve_inside_project(request, body.image_path)
    try: return request.app.state.ctx.engine_service.test_local_image(str(target))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail={"code": "FILE_NOT_FOUND", "message": str(e)})
    except HTTPException: raise
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "IMAGE_TEST_FAILED", "message": str(e)})

@router.post("/test-image-upload")
async def test_uploaded_image(request: Request, filename: str = "upload.png"):
    raw = await _read_upload_limited(request)
    if not raw:
        raise HTTPException(status_code=400, detail={"code": "INVALID_PARAMS", "message": "上传体为空"})
    try: return request.app.state.ctx.engine_service.test_image_bytes(raw, filename=filename)
    except HTTPException: raise
    except Exception as e:
        raise HTTPException(status_code=400, detail={"code": "IMAGE_TEST_FAILED", "message": str(e)})

@router.get("/preview.jpg")
def get_preview_image(request: Request):
    raw, ts = request.app.state.ctx.engine_service.get_preview_bytes()
    if raw is None: return Response(status_code=204)
    return Response(content=raw, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Preview-Timestamp": str(ts)})

@router.get("/preview-data-url")
def get_preview_data_url(request: Request):
    import base64
    raw, ts = request.app.state.ctx.engine_service.get_preview_bytes()
    if raw is None:
        return {"ok": False, "ts": 0, "data_url": None}
    b64 = base64.b64encode(raw).decode("ascii")
    return {"ok": True, "ts": ts, "data_url": f"data:image/jpeg;base64,{b64}"}