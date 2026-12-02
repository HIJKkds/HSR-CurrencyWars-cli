@echo off
setlocal
REM Open standalone always-on-top Agent thinking overlay (idempotent, no focus steal, capture-excluded)
call "%~dp0cw.cmd" overlay open %*
exit /b %ERRORLEVEL%
