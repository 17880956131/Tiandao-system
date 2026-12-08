@echo off
chcp 65001 >nul
echo.
echo ========================================
echo   Tiandao System - Quick Start
echo ========================================
echo.

cd /d "%~dp0"
rem [2026-11-12] 解释器真源 = pyvenv.cfg home（裸基础解释器）：venv 上下文阻断 CAP_DSHOW 摄像头
set "BASEHOME="
for /f "tokens=2 delims==" %%a in ('findstr /b /i "home" "%~dp0.venv\pyvenv.cfg" 2^>nul') do set "BASEHOME=%%a"
if defined BASEHOME set "BASEHOME=%BASEHOME: =%"
set VENV_PY=%~dp0.venv\Scripts\python.exe
if defined BASEHOME if exist "%BASEHOME%\python.exe" set "VENV_PY=%BASEHOME%\python.exe"
set PYTHONPATH=%~dp0src;%~dp0.venv\Lib\site-packages

if not exist "%VENV_PY%" (
    echo [ERROR] Virtual env python.exe not found: %VENV_PY%
    echo        Please create .venv and install requirements\venv_lock.txt
    pause
    exit /b 1
)

:menu
echo Select operation:
echo   1. Quick Start (Start all components)
echo   2. Monitor Panel (View system status)
echo   3. Service Status (Check ports)
echo   4. Stop all services
echo   5. Exit
echo.

set /p choice="Enter option (1-5): "

if "%choice%"=="1" goto :start
if "%choice%"=="2" goto :monitor
if "%choice%"=="3" goto :services
if "%choice%"=="4" goto :stop
if "%choice%"=="5" goto :exit

echo Invalid option, please try again
echo.
goto :menu

:start
echo.
echo Starting Tiandao System...
echo.
"%VENV_PY%" scripts\start.py
if errorlevel 1 (
    echo.
    echo Start failed, please check error messages
) else (
    echo.
    echo System stopped
)
echo.
pause
goto :menu

:monitor
echo.
echo Opening monitor panel...
echo [INFO] 运行诊断: %VENV_PY% scripts\start.py diagnose
echo        %VENV_PY% scripts\start.py diagnose
echo.
pause
goto :menu

:services
echo.
echo Checking service status...
"%VENV_PY%" health_check.py --smoke
if errorlevel 1 (
    echo [WARN] 无法获取服务状态，请确保系统已启动
)
echo.
pause
goto :menu

:stop
echo.
echo Stopping all services...
echo.

for /f "tokens=2" %%a in ('tasklist /FI "IMAGENAME eq python.exe" /FO LIST ^| find "PID:"') do (
    setlocal enabledelayedexpansion
    set pid=%%a
    set pid=!pid: =!
    echo Stopping process: !pid!
    taskkill /F /PID !pid!
    endlocal
)

echo.
echo All services stopped
echo.
pause
goto :menu

:exit
echo.
echo Goodbye!
echo.
exit /b 0