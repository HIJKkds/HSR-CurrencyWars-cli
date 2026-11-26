@echo off
chcp 65001 >nul
setlocal

set "WORKING_DIR=%~dp0"
set "VENV_PY=%WORKING_DIR%..\YOLO\.venv\Scripts\python.exe"
set "DESKTOP_DIR=%WORKING_DIR%desktop"
set "TAURI_EXE=%DESKTOP_DIR%\src-tauri\target\release\currency-war-desktop.exe"

if not exist "%VENV_PY%" (
    set "VENV_PY=python"
)

echo [1/2] 启动本地后端服务 (127.0.0.1:18765)...
start "CurrencyWarAPI" /MIN "%VENV_PY%" "%WORKING_DIR%api_server.py" --port 18765

timeout /t 2 /nobreak >nul

if exist "%TAURI_EXE%" (
    echo [2/2] 启动 Tauri 桌面客户端...
    start "" "%TAURI_EXE%"
    exit /b 0
)

echo [2/2] 未发现已编译的 Tauri 可执行文件，正在以开发模式启动前端 (http://127.0.0.1:1420)...
cd /d "%DESKTOP_DIR%"
where cargo >nul 2>&1
if %errorlevel%==0 (
    where link >nul 2>&1
    if %errorlevel%==0 (
        npm run tauri dev
        exit /b %errorlevel%
    )
)
start "" "http://127.0.0.1:1420"
npm run dev
