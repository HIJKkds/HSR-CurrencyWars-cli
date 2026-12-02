@echo off
setlocal
set "PYTHONUTF8=1"
set "CW_PLUGIN_DIR=%~dp0"
if "%CW_APP_DIR%"=="" set "CW_APP_DIR=%~dp0..\autochess"
if "%CW_PYTHON%"=="" set "CW_PYTHON=%~dp0..\YOLO\.venv\Scripts\python.exe"
if not exist "%CW_PYTHON%" set "CW_PYTHON=python"
"%CW_PYTHON%" "%CW_PLUGIN_DIR%bridge.py" %*
exit /b %ERRORLEVEL%
