"""api/server.py - FastAPI 应用工厂与实时事件 WebSocket 网关"""
from __future__ import annotations

import asyncio
import inspect
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.engine_service import EngineService
from api.event_bus import EventBus
from api.game_detector import GameProcessDetector
from api.preferences_service import PreferencesService
from api.routers import agent as agent_router_mod
from api.routers import engine, preferences, season, studio, system, tools
from api.schemas import ExtensionModuleInfo, GameProcessStatus
from api.season_service import SeasonDataService
from core.infra.local_auth import is_allowed_host, is_allowed_origin, is_csrf_simple_post, verify_bearer_token
from core.settings import GLOBAL_SETTINGS
from core.settings_adapter import SettingsAdapter

_REGISTERED_EXTENSIONS: List[Tuple[APIRouter, ExtensionModuleInfo]] = []

#: 唯一允许匿名访问的只读探活端点（供桌面端/CLI 判断后端是否已就绪）。
HEALTH_PATH = "/api/v1/system/health"

#: Bearer / 来源校验失败的错误码（与 contract/cw-bridge.v1.json 一致）。
ERR_UNAUTHORIZED = "unauthorized"
ERR_FORBIDDEN_ORIGIN = "forbidden_origin"
ERR_FORBIDDEN_HOST = "forbidden_host"

def resolve_api_auth_token(explicit: Optional[str] = None) -> Optional[str]:
    """解析本地 API 会话令牌：显式参数优先，其次环境变量 CW_API_TOKEN；空值=关闭鉴权。"""
    if explicit is not None:
        return str(explicit).strip() or None
    return str(os.environ.get("CW_API_TOKEN", "") or "").strip() or None

def _security_failure(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={
        "ok": False, "code": code, "reason": code, "message": message, "error": message,
    })

def _security_violation(headers: Any, params: Any, token: Optional[str], *, check_bearer: bool = True,
                        check_csrf: bool = False, method: str = "GET", cookies: Optional[Any] = None) -> Optional[Tuple[int, str, str]]:
    """本地安全校验（HTTP 中间件与 WebSocket 握手共用）：Host / Origin / CSRF / Bearer。"""
    host, origin = headers.get("host"), headers.get("origin")
    if not is_allowed_host(host): return 403, ERR_FORBIDDEN_HOST, f"Host 不在本地回环白名单: {host!r}"
    if not is_allowed_origin(origin): return 403, ERR_FORBIDDEN_ORIGIN, f"Origin 不在允许列表: {origin!r}"
    has_custom_auth_header = bool((headers.get("x-cw-token") or "").strip() or (headers.get("authorization") or "").strip())
    if check_csrf and (not has_custom_auth_header) and is_csrf_simple_post(method, headers.get("content-type"), origin):
        return 403, ERR_FORBIDDEN_ORIGIN, "拒绝跨源简单请求（text/plain POST）"
    if check_bearer and token:
        provided = headers.get("x-cw-token") or params.get("token")
        if not verify_bearer_token(token, headers.get("authorization"), provided):
            return 401, ERR_UNAUTHORIZED, "缺少或错误的会话令牌"
    return None


def register_extension_router(router: APIRouter, meta: ExtensionModuleInfo) -> None:
    """注册自定义业务扩展路由，应用启动时自动挂载并向前端暴露"""
    _REGISTERED_EXTENSIONS.append((router, meta))

@dataclass
class AppContext:
    event_bus: EventBus
    game_detector: GameProcessDetector
    season_service: SeasonDataService
    preferences_service: PreferencesService
    engine_service: EngineService
    settings_adapter: SettingsAdapter
    extensions: List[ExtensionModuleInfo] = field(default_factory=list)
    agent_service: Optional[Any] = None

def create_app(
    project_root: Optional[Path] = None,
    custom_game_probe: Optional[Callable[[], GameProcessStatus]] = None,
    enable_watcher: bool = True,
    auth_token: Optional[str] = None,
) -> FastAPI:
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    effective_token = resolve_api_auth_token(auth_token)

    event_bus = EventBus()
    settings_adapter = SettingsAdapter(GLOBAL_SETTINGS)
    game_detector = GameProcessDetector(event_bus=event_bus, poll_interval_s=0.6, custom_probe=custom_game_probe)
    season_service = SeasonDataService(project_root=root, event_bus=event_bus)
    preferences_service = PreferencesService(project_root=root, event_bus=event_bus, settings_adapter=settings_adapter)
    engine_service = EngineService(event_bus=event_bus, game_detector=game_detector, season_service=season_service,
                                   settings_adapter=settings_adapter, project_root=root)
    ctx = AppContext(
        event_bus=event_bus, game_detector=game_detector, season_service=season_service,
        preferences_service=preferences_service, engine_service=engine_service, settings_adapter=settings_adapter,
        extensions=[meta for _, meta in _REGISTERED_EXTENSIONS],
    )
    # Agent Bridge 统一收编：唯一视觉识别器与 EngineService 共享，思考/输出经 EventBus 推流到 Tauri 悬浮窗
    agent_service = agent_router_mod.AgentBridgeService(
        ctx=ctx, engine_service=engine_service, event_bus=event_bus, project_root=root)
    ctx.agent_service = agent_service
    # 硬互斥隔离：Agent 接管期间禁止启动/恢复内置自动对局，且停止自动对局时绝不误释放 Agent 共享的识别器
    engine_service.set_agent_isolation_hooks(
        is_takeover_active=agent_service.is_takeover_active,
        is_recognizer_in_use=agent_service.uses_recognizer,
    )
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        event_bus.bind_loop(asyncio.get_running_loop())
        game_detector.detect(emit_if_changed=False)
        if enable_watcher:
            game_detector.start_watching()
        try:
            yield
        finally:
            game_detector.stop_watching()
            try:
                studio.shutdown_studio()
            except Exception:
                pass
            # 统一后端退出顺序：先摘 Agent Bridge（只摘链不释放共享识别器/采集器），再关闭引擎
            try:
                agent_service.close()
            except Exception:
                pass
            engine_service.shutdown()

    app = FastAPI(title="货币战争桌面端本地服务", version="1.0.0", lifespan=lifespan)
    app.state.ctx = ctx
    app.state.auth_token = effective_token
    app.state.auth_enabled = bool(effective_token)
    @app.middleware("http")
    async def local_security_middleware(request, call_next):
        """本地回环安全中间件：Host / Origin / CSRF / Bearer 校验（纯 JSON API 模式）。"""
        method_up = request.method.upper()
        path = request.url.path
        exempt = method_up == "OPTIONS" or path == HEALTH_PATH
        violation = _security_violation(request.headers, request.query_params, effective_token,
                                        check_bearer=not exempt, check_csrf=True, method=request.method)
        if violation is not None:
            status_code, code, message = violation
            response = _security_failure(status_code, code, message)
            if status_code == 401: response.headers["WWW-Authenticate"] = "Bearer"
            return response
        return await call_next(request)

    cors_kwargs = dict(
        allow_origins=["http://127.0.0.1:1420", "http://localhost:1420", "http://127.0.0.1:18765",
                       "http://localhost:18765", "http://tauri.localhost", "https://tauri.localhost",
                       "tauri://localhost"],
        allow_origin_regex=r"^(https?://(127\.0\.0\.1|localhost)(:\d+)?|https?://tauri\.localhost|tauri://localhost)$",
        allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
    if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
        cors_kwargs["allow_private_network"] = True
    app.add_middleware(CORSMiddleware, **cors_kwargs)
    @app.middleware("http")
    async def allow_private_network_access(request, call_next):
        response = await call_next(request)
        origin = request.headers.get("origin")
        if (request.headers.get("access-control-request-private-network") == "true"
                and origin and is_allowed_origin(origin)):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    app.include_router(system.router)
    app.include_router(agent_router_mod.router)
    app.include_router(engine.router)
    app.include_router(season.router)
    app.include_router(tools.router)
    app.include_router(preferences.router)
    # Data Studio JSON API 路由（原独立 HTML 工作台已合并至 Tauri React 桌面端，此处仅保留 JSON API）
    app.include_router(studio.router)
    studio.bind_runtime(engine_service)
    studio.set_project_root(None)

    for ext_router, _meta in _REGISTERED_EXTENSIONS:
        app.include_router(ext_router)
    @app.websocket("/ws/events")
    async def websocket_events(ws: WebSocket):
        """握手前校验 Host / Origin / Bearer（非法一律 policy violation 1008 关闭）。"""
        if _security_violation(ws.headers, ws.query_params, effective_token, cookies=ws.cookies) is not None:
            await ws.close(code=1008)
            return
        await ws.accept()
        queue = event_bus.subscribe()
        try:
            # 建连时先推送一次初始快照，避免前端闪屏
            await ws.send_json({"topic": "bootstrap", "data": {
                "game_status": game_detector.latest.model_dump(),
                "engine_status": engine_service.get_engine_status().model_dump(),
                "match_state": engine_service.get_match_state().model_dump(),
                "preferences": preferences_service.get_preferences().model_dump(),
                "tools": preferences_service.get_tools().model_dump(),
                "logs": [e.model_dump() for e in engine_service.get_logs(limit=60)],
                # Tauri 右上角悬浮窗启动时即可拿全量 feed，避免首屏空白
                "agent_feed": agent_service.get_feed_snapshot(),
            }})
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20.0)
                    await ws.send_json(event)
                except asyncio.TimeoutError:
                    await ws.send_json({"topic": "ping", "data": {}})
        except WebSocketDisconnect:
            pass
        finally:
            event_bus.unsubscribe(queue)

    return app