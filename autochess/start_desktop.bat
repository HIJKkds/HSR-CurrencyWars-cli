@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

:: 桌面端正式入口已移至仓库根目录 ..\currency-war-desktop.exe
:: 本脚本仅作为开发调试与兼容入口，不再执行不稳定的 .bat PowerShell 提权；
:: 日常使用请直接右键主目录 currency-war-desktop.exe ->「以管理员身份运行」。

set "WORKING_DIR=%~dp0"
set "ROOT_EXE=%WORKING_DIR%..\currency-war-desktop.exe"
set "RELEASE_EXE=%WORKING_DIR%desktop\src-tauri\target\release\currency-war-desktop.exe"
set "VENV_PY=%WORKING_DIR%..\YOLO\.venv\Scripts\python.exe"
set "DESKTOP_DIR=%WORKING_DIR%desktop"
set "API_PORT=18765"

if exist "%ROOT_EXE%" (
    echo [提示] 请优先直接右键项目主目录下的 currency-war-desktop.exe 选择「以管理员身份运行」。
    start "" "%ROOT_EXE%"
    exit /b 0
)

if exist "%RELEASE_EXE%" (
    echo [提示] 正在启动本地编译版 currency-war-desktop.exe...
    start "" "%RELEASE_EXE%"
    exit /b 0
)

:: DEV 分支必须使用捆绑 venv 的绝对路径解释器；找不到时直接报错退出，
:: 绝不回退到裸 "python"（避免误用 Windows 应用商店别名或系统里来路不明的解释器）。
if not exist "%VENV_PY%" (
    echo [错误] 未找到捆绑 Python 解释器: "%VENV_PY%"
    echo        请先创建 YOLO\.venv 虚拟环境，或改用项目根目录的 currency-war-desktop.exe 启动。
    echo        出于安全考虑，本脚本不会回退到裸 "python" 命令。
    exit /b 1
)

echo [DEV 1/2] Checking local API service (127.0.0.1:%API_PORT%)...
"%VENV_PY%" -c "import urllib.request,sys; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); sys.exit(0 if op.open('http://127.0.0.1:%API_PORT%/api/v1/system/health', timeout=0.5).status==200 else 1)" >nul 2>&1
if %errorlevel% neq 0 (
    echo [DEV 1/2] Starting local API service (127.0.0.1:%API_PORT%)...
    rem 本机开发调试专用：显式追加 --no-auth 关闭本地 API 会话令牌鉴权，
    rem 仅绑定 127.0.0.1 回环地址供 Vite dev 调试，切勿用于日常使用或对外发布。
    start "CurrencyWarAPI" /MIN "%VENV_PY%" "%WORKING_DIR%api_server.py" --port %API_PORT% --no-auth
    rem 就绪探活：每次探测都显式 close() 套接字，避免句柄泄漏（旧实现每轮循环泄漏一个 socket）。
    set "API_READY="
    for /l %%I in (1,1,24) do (
        if not defined API_READY (
            "%VENV_PY%" -c "import socket,sys;s=socket.socket();s.settimeout(0.4);rc=s.connect_ex(('127.0.0.1',%API_PORT%));s.close();sys.exit(0 if rc==0 else 1)" >nul 2>&1
            if not errorlevel 1 (set "API_READY=1") else (ping -n 2 127.0.0.1 >nul)
        )
    )
    if not defined API_READY (
        echo [警告] 本地 API 服务在约 24 秒内未就绪，请查看 logs\api_server.log。
    )
)

echo [DEV 2/2] Launching Vite dev server (http://127.0.0.1:1420)...
cd /d "%DESKTOP_DIR%"
npm run dev