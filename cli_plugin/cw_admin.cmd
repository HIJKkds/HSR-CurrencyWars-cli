@echo off
setlocal
REM Launch Currency Wars CLI daemon with Windows UAC admin elevation (127.0.0.1:18766)
call "%~dp0cw.cmd" daemon start --elevate %*
exit /b %ERRORLEVEL%
