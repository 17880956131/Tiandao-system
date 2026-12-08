@echo off
rem ============================================================================
rem 天道系统后端服务启动器（P1031 —— 后端服务化）
rem ----------------------------------------------------------------------------
rem 用途：由 Windows 计划任务（TiandaoBackend）调用，提供"常驻父进程"。
rem
rem 为什么需要它：
rem   P484 进程架构铁律 = 进程树父死子亡（Job Object + KILL_ON_JOB_CLOSE）。
rem   直接用 Start-Process / 一次性 shell 拉起后端时，启动 shell 秒退 → 整棵树被杀
rem   （2026-11-10/11 反复实测：启动 8-10 分钟后中途静默消失）。
rem   由任务计划器（常驻服务）作为父进程→后端树不受交互 shell 退出影响。
rem
rem env 说明：必须用"用户账户"运行本任务（而非 SYSTEM），因为：
rem   - 音频 worker 的 _resolve_interp 依赖 %APPDATA%\uv\python（用户目录）
rem   - 模型/数据/日志都相对项目根，但 uv python、临时目录在用户 profile 下
rem
rem 管理：
rem   启动 schtasks /run /tn TiandaoBackend
rem   停止 schtasks /end /tn TiandaoBackend   （后端自身 P993 会做层级化停机）
rem   查询 schtasks /query /tn TiandaoBackend /v /fo LIST
rem   删除 schtasks /delete /tn TiandaoBackend /f
rem ============================================================================
setlocal
cd /d "%~dp0.."
rem [2026-11-12] 解释器真源 = .venv\pyvenv.cfg 的 home（裸基础解释器），不再走 venv 内 shim。
rem 原因：venv 上下文（sys.prefix 指向 .venv）下 cv2 CAP_DSHOW 恒 isOpened=False
rem   （实测 3 个 venv 全 False、2 个裸解释器全 True）；uv shim 链退出时还触发
rem   forrtl error(200) window-CLOSE。裸解释器不自带 venv 依赖，故 PYTHONPATH 补 site-packages。
set "BASEHOME="
for /f "tokens=2 delims==" %%a in ('findstr /b /i "home" ".venv\pyvenv.cfg" 2^>nul') do set "BASEHOME=%%a"
if defined BASEHOME set "BASEHOME=%BASEHOME: =%"
set "PY=.venv\Scripts\python.exe"
if defined BASEHOME if exist "%BASEHOME%\python.exe" set "PY=%BASEHOME%\python.exe"
set PYTHONPATH=src;.venv\Lib\site-packages
if not exist "logs" mkdir "logs"

echo [%date% %time%] TiandaoBackend launcher starting interp=%PY% >> "logs\service_stdout.log"
"%PY%" main.py start --no-browser >> "logs\service_stdout.log" 2>&1
echo [%date% %time%] TiandaoBackend launcher exited code=%ERRORLEVEL% >> "logs\service_stdout.log"
endlocal
