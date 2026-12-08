@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo   ╔════════════════════════════════╗
echo   ║   Tiandao 桌面后台监控 GUI    ║
echo   ╚════════════════════════════════╝
echo.
echo   启动中...
echo.

rem [2026-11-21] 解释器真源 = pyvenv.cfg home（裸基础解释器）：venv 上下文阻断 CAP_DSHOW。
set "PROJECT_ROOT=%~dp0"
set "BASEHOME="
for /f "tokens=2 delims==" %%a in ('findstr /b /i "home" "%PROJECT_ROOT%.venv\pyvenv.cfg" 2^>nul') do set "BASEHOME=%%a"
if defined BASEHOME set "BASEHOME=%BASEHOME: =%"
set "VENV_PY=python"
if defined BASEHOME if exist "%BASEHOME%\python.exe" set "VENV_PY=%BASEHOME%\python.exe"
set "PYTHONPATH=%PROJECT_ROOT%src;%PROJECT_ROOT%.venv\Lib\site-packages"

"%VENV_PY%" scripts/tiandao_desktop_gui.py
pause
