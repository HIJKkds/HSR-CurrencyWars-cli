# 货币战争 Tauri v2 桌面端架构与扩展接口说明

## 目录结构

- `api/`：无 PyQt 依赖的本地 FastAPI + WebSocket 服务层
  - `api/schemas.py`：Pydantic v2 强类型接口契约
  - `api/event_bus.py`：线程安全主题事件总线（同步线程发布 -> WebSocket / 内部插件订阅）
  - `api/game_detector.py`：《崩坏：星穹铁道》(`StarRail.exe`) 启动与窗口前置检测
  - `api/season_service.py`：动态读取当前激活赛季（`assets/seasons/active_season.yaml` + `data/*.json`）
  - `api/engine_service.py`：对局引擎托管、截图识别、战报导出与阵容码
  - `api/preferences_service.py`：前台偏好设置与道具开关持久化（`data/desktop_preferences.json`）
  - `api/routers/`：按业务域拆分的 `/api/v1/*` 路由
- `api_server.py`：后端服务独立入口（默认 `127.0.0.1:18765`）
- `desktop/`：Tauri v2 + React 19 + TypeScript + Tailwind CSS v4 桌面端
  - `desktop/src/registry/modules.ts`：前端页面与命令注册中心
  - `desktop/src/services/apiClient.ts`：统一 REST 客户端
  - `desktop/src/services/wsClient.ts`：自动重连 WebSocket 事件客户端
  - `desktop/src/services/tauriBridge.ts`：Tauri v2 原生能力抽象（浏览器开发时自动降级）
  - `desktop/src-tauri/src/lib.rs`：双窗口（无框主窗 + 透明穿透悬浮窗）、系统托盘、全局快捷键与 Python 后端进程托管
- `start_desktop.bat`：一键启动脚本

## 扩展接口

### 1. 后端扩展路由 (`register_extension_router`)

新增业务模块无需修改 `api/server.py`：

```python
from fastapi import APIRouter
from api.schemas import ExtensionModuleInfo
from api.server import register_extension_router

my_router = APIRouter(prefix="/api/v1/ext/demo", tags=["demo"])

@my_router.get("/ping")
def ping():
    return {"ok": True}

register_extension_router(
    my_router,
    ExtensionModuleInfo(
        id="demo",
        name="示例扩展",
        prefix="/api/v1/ext/demo",
        version="1.0.0",
        description="自定义扩展接口示例",
    ),
)
```

已挂载的扩展可通过 `GET /api/v1/system/extensions` 动态查询。

### 2. 实时事件总线 (`EventBus` & `/ws/events`)

- 后端插件监听：`app.state.ctx.event_bus.add_hook("engine.state", callback)`（传 `"*"` 订阅全部主题）。
- 现有广播主题：
  - `bootstrap`：WebSocket 首次建连快照
  - `game.status`：《崩坏：星穹铁道》启动/最小化/退出状态变更
  - `engine.status`：运行 / 暂停 / 停止 / 紧急停止状态
  - `engine.state`：实时节点、金币、生命、场上/备战席、已生效羁绊
  - `engine.log`：实时运行日志
  - `engine.frame`：最新游戏预览帧时间戳
  - `hud.sync`：透明穿透悬浮窗状态同步
  - `strategy.updated` / `preferences.updated` / `tools.updated`：配置变更同步

### 3. 前端扩展页面与命令 (`registry/modules.ts`)

```ts
import { registerPage, registerCommand } from "./registry/modules";

registerPage({
  id: "alias_tuner",
  label: "别名",
  icon: "plugin",
  order: 50,
  component: AliasTunerPage,
});

registerCommand({
  id: "open-alias-tuner",
  title: "打开别名标注工具",
  hint: "扩展",
  action: () => useAppStore.getState().setActiveTab("alias_tuner"),
});
```

### 4. Tauri v2 原生命令 (`src-tauri/src/lib.rs`)

- `set_hud_visible(visible: bool)`：显隐并强制开启悬浮窗鼠标穿透
- `toggle_hud_window()`：切换悬浮窗状态
- `sync_hud_geometry(x, y, width, height)`：将透明悬浮窗对齐至游戏窗口区域
- 全局快捷键事件：`hotkey://toggle-run` (`F7`)、`hotkey://capture` (`F8`)、`hotkey://toggle-hud` (`F9`)、`hotkey://emergency-abort` (`Shift+Esc`)
