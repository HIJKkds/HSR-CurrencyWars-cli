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

if not exist "%VENV_PY%" (
    set "VENV_PY=python"
)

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

echo [DEV 1/2] Checking local API service (127.0.0.1:%API_PORT%)...
"%VENV_PY%" -c "import urllib.request,sys; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); sys.exit(0 if op.open('http://127.0.0.1:%API_PORT%/api/v1/system/health', timeout=0.5).status==200 else 1)" >nul 2>&1
if %errorlevel% neq 0 (
    echo [DEV 1/2] Starting local API service (127.0.0.1:%API_PORT%)...
    start "CurrencyWarAPI" /MIN "%VENV_PY%" "%WORKING_DIR%api_server.py" --port %API_PORT%
    "%VENV_PY%" -c "import socket,time; [time.sleep(0.25) for _ in range(48) if socket.socket().connect_ex(('127.0.0.1',%API_PORT%))!=0]" >nul 2>&1
)

echo [DEV 2/2] Launching Vite dev server (http://127.0.0.1:1420)...
cd /d "%DESKTOP_DIR%"
npm run dev
