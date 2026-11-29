@echo off
setlocal
set "PYTHONUTF8=1"
set "CW_WORKING=%~dp0"
set "CW_PYTHON=%~dp0..\YOLO\.venv\Scripts\python.exe"
if not exist "%CW_PYTHON%" set "CW_PYTHON=python"
set "PYTHONPATH=%CW_WORKING%;%PYTHONPATH%"
"%CW_PYTHON%" -m core.agent_bridge.cli %*
exit /b %ERRORLEVEL%
