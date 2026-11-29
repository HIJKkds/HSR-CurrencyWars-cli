@echo off
setlocal
REM 一键通过 Windows 标准 UAC 弹窗以管理员权限启动货币战争视觉+操控守护进程 (127.0.0.1:18765)
REM 启动后 DSH / Antigravity 均无需自身提权即可直接通过本地回环接口操控《崩坏：星穹铁道》
set "PYTHONUTF8=1"
set "CW_WORKING=A:\StarRailAutoChess\working"
set "CW_PYTHON=A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe"
if not exist "%CW_PYTHON%" set "CW_PYTHON=python"
set "PYTHONPATH=%CW_WORKING%;%PYTHONPATH%"
"%CW_PYTHON%" -m core.agent_bridge.cli daemon start --elevate %*
exit /b %ERRORLEVEL%
