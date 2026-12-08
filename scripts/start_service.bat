@echo off
REM 天道系统服务常驻启动脚本（P461 常驻机制 + P515 入口收敛）
REM
REM 【P515 入口收敛】唯一守护入口 = adaptive_watchdog.py
REM   不再直接 start.py——此前 start_service.bat 与 adaptive_watchdog
REM   双守护并存、互不知晓，反复拉起系统（每次装配 30s~3min 烧电）。
REM   现在统一由看门狗负责：拉起 main.py start → 监控退出码/心跳 → 崩溃重启；
REM   看门狗自身有单实例锁（adaptive_watchdog.pid），重复拉起会被拦（退出码 0）。
REM   若系统已在运行，main.py 的单实例锁会拦截看门狗拉起的实例，
REM   看门狗视为"正常退出"收敛（退出码 0）。
REM
REM 供 Windows 计划任务/手动调用，保证服务端不随终端会话退出
cd /d "%~dp0.."
set "BASEHOME="
for /f "tokens=2 delims==" %%a in ('findstr /b /i "home" ".venv\pyvenv.cfg" 2^>nul') do set "BASEHOME=%%a"
if defined BASEHOME set "BASEHOME=%BASEHOME: =%"
set "PY=.venv\Scripts\python.exe"
if defined BASEHOME if exist "%BASEHOME%\python.exe" set "PY=%BASEHOME%\python.exe"
set PYTHONPATH=src;.venv\Lib\site-packages
"%PY%" scripts\adaptive_watchdog.py
