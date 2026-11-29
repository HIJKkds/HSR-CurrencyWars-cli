@echo off
setlocal
REM 一键打开货币战争独立置顶 Agent 思维悬浮窗（不抢游戏焦点、防截屏遮挡、Ctrl+Shift+T 切换穿透）
set "PYTHONUTF8=1"
set "CW_WORKING=A:\StarRailAutoChess\working"
set "CW_PYTHONW=A:\StarRailAutoChess\YOLO\.venv\Scripts\pythonw.exe"
if not exist "%CW_PYTHONW%" set "CW_PYTHONW=A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe"
if not exist "%CW_PYTHONW%" set "CW_PYTHONW=pythonw"
set "PYTHONPATH=%CW_WORKING%;%PYTHONPATH%"
start "" "%CW_PYTHONW%" -X utf8 -m core.agent_bridge.overlay %*
exit /b 0
