# -*- coding: utf-8 -*-
"""
api/server.py - FastAPI 应用工厂与实时事件 WebSocket 网关

扩展方式：
    from api import create_app, register_extension_router
    register_extension_router(my_router, ExtensionModuleInfo(id="my_ext", name="自定义模块", prefix="/api/v1/ext/my"))
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from api.engine_service import EngineService
from api.event_bus import EventBus
from api.game_detector import GameProcessDetector
from api.preferences_service import PreferencesService
from api.routers import engine, preferences, season, system, tools
from api.schemas import ExtensionModuleInfo, GameProcessStatus
from api.season_service import SeasonDataService
from core.settings import GLOBAL_SETTINGS
from core.settings_adapter import SettingsAdapter


_REGISTERED_EXTENSIONS: List[Tuple[APIRouter, ExtensionModuleInfo]] = []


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


def create_app(
    project_root: Optional[Path] = None,
    custom_game_probe: Optional[Callable[[], GameProcessStatus]] = None,
    enable_watcher: bool = True,
) -> FastAPI:
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()

    event_bus = EventBus()
    settings_adapter = SettingsAdapter(GLOBAL_SETTINGS)
    game_detector = GameProcessDetector(
        event_bus=event_bus,
        poll_interval_s=0.6,
        custom_probe=custom_game_probe,
    )
    season_service = SeasonDataService(project_root=root, event_bus=event_bus)
    preferences_service = PreferencesService(
        project_root=root,
        event_bus=event_bus,
        settings_adapter=settings_adapter,
    )
    engine_service = EngineService(
        event_bus=event_bus,
        game_detector=game_detector,
        season_service=season_service,
        settings_adapter=settings_adapter,
        project_root=root,
    )
    ctx = AppContext(
        event_bus=event_bus,
        game_detector=game_detector,
        season_service=season_service,
        preferences_service=preferences_service,
        engine_service=engine_service,
        settings_adapter=settings_adapter,
        extensions=[meta for _, meta in _REGISTERED_EXTENSIONS],
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        event_bus.bind_loop(loop)
        game_detector.detect(emit_if_changed=False)
        if enable_watcher:
            game_detector.start_watching()
        try:
            yield
        finally:
            game_detector.stop_watching()
            engine_service.shutdown()

    app = FastAPI(
        title="货币战争桌面端本地服务",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.ctx = ctx

    import inspect

    cors_kwargs = dict(
        allow_origins=[
            "http://127.0.0.1:1420",
            "http://localhost:1420",
            "http://127.0.0.1:18765",
            "http://localhost:18765",
            "http://tauri.localhost",
            "https://tauri.localhost",
            "tauri://localhost",
        ],
        allow_origin_regex=r"^(https?://(127\.0\.0\.1|localhost)(:\d+)?|https?://tauri\.localhost|tauri://localhost)$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
        cors_kwargs["allow_private_network"] = True

    app.add_middleware(CORSMiddleware, **cors_kwargs)

    @app.middleware("http")
    async def allow_private_network_access(request, call_next):
        response = await call_next(request)
        if request.headers.get("access-control-request-private-network") == "true":
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    app.include_router(system.router)
    app.include_router(engine.router)
    app.include_router(season.router)
    app.include_router(tools.router)
    app.include_router(preferences.router)

    for ext_router, _meta in _REGISTERED_EXTENSIONS:
        app.include_router(ext_router)

    @app.websocket("/ws/events")
    async def websocket_events(ws: WebSocket):
        await ws.accept()
        queue = event_bus.subscribe()
        try:
            # 建连时先推送一次初始快照，避免前端闪屏
            await ws.send_json(
                {
                    "topic": "bootstrap",
                    "data": {
                        "game_status": game_detector.latest.model_dump(),
                        "engine_status": engine_service.get_engine_status().model_dump(),
                        "match_state": engine_service.get_match_state().model_dump(),
                        "preferences": preferences_service.get_preferences().model_dump(),
                        "tools": preferences_service.get_tools().model_dump(),
                        "logs": [e.model_dump() for e in engine_service.get_logs(limit=60)],
                    },
                }
            )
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
