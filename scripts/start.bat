@echo off
REM 天道系统 — 跨机便携启动脚本
REM 自动检测项目路径，无需手动修改任何配置

cd /d "%~dp0"
set PROJECT_ROOT=%~dp0
set PYTHONPATH=%PROJECT_ROOT%src;%PROJECT_ROOT%.venv\Lib\site-packages
rem [2026-11-12] 解释器真源 = pyvenv.cfg home（裸基础解释器）。venv 上下文（sys.prefix
rem 指向 .venv）会让 cv2 CAP_DSHOW 恒 isOpened=False（实测 3 venv 全 False / 2 裸解释器全 True）。
set "BASEHOME="
for /f "tokens=2 delims==" %%a in ('findstr /b /i "home" "%PROJECT_ROOT%.venv\pyvenv.cfg" 2^>nul') do set "BASEHOME=%%a"
if defined BASEHOME set "BASEHOME=%BASEHOME: =%"
set VENV_PY=%PROJECT_ROOT%.venv\Scripts\python.exe
if defined BASEHOME if exist "%BASEHOME%\python.exe" set "VENV_PY=%BASEHOME%\python.exe"

echo ================================================================
echo   天道系统 — 便携启动  v2.1
echo ================================================================
echo   项目根目录: %PROJECT_ROOT%
echo   虚拟环境: %VENV_PY%
echo.

REM 1. 检查虚拟环境
if not exist "%VENV_PY%" (
    echo [错误] 未找到虚拟环境 python.exe!
    echo       请先创建 .venv 并安装依赖: requirements\venv_lock.txt
    pause
    exit /b 1
)
"%VENV_PY%" --version 2>&1 | findstr /i "3\.1[0-9]" >nul
if %errorlevel% neq 0 (
    echo [警告] 推荐 Python 3.10+, 当前版本:
    "%VENV_PY%" --version
    echo.
)

REM 2. 检查核心依赖
echo [检查] 核心依赖...
"%VENV_PY%" -c "import numpy; print('  numpy', numpy.__version__)" 2>nul || set DEPS_MISSING=1
"%VENV_PY%" -c "import flask; print('  flask OK')" 2>nul || set DEPS_MISSING=1
"%VENV_PY%" -c "from PIL import Image; print('  Pillow OK')" 2>nul || set DEPS_MISSING=1

if defined DEPS_MISSING (
    echo.
    echo [警告] 部分核心依赖缺失，请安装:
    echo   "%VENV_PY%" -m pip install -r requirements\venv_lock.txt
    pause
    exit /b 1
)

REM 3. 初始化数据目录
if not exist "%PROJECT_ROOT%data" mkdir "%PROJECT_ROOT%data"
if not exist "%PROJECT_ROOT%data\checkpoints" mkdir "%PROJECT_ROOT%data\checkpoints"
if not exist "%PROJECT_ROOT%data\states" mkdir "%PROJECT_ROOT%data\states"
if not exist "%PROJECT_ROOT%data\knowledge" mkdir "%PROJECT_ROOT%data\knowledge"
if not exist "%PROJECT_ROOT%data\weights" mkdir "%PROJECT_ROOT%data\weights"
if not exist "%PROJECT_ROOT%logs" mkdir "%PROJECT_ROOT%logs"

REM 4. 选择启动模式
echo.
echo   请选择启动模式:
echo    [1] 集成测试 (编译+功能验证  ~60秒)
echo    [2] 启动诊断检测
echo    [3] 全链启动 (test → diagnose → start)
echo    [4] 直接启动系统 (start)
echo    [5] 训练模式 (train --steps 50)
echo.
set /p MODE="> 输入数字[1-5]: "

if "%MODE%"=="1" (
    "%VENV_PY%" scripts\start.py test
    goto :end
)
if "%MODE%"=="2" (
    "%VENV_PY%" scripts\start.py diagnose
    goto :end
)
if "%MODE%"=="3" (
    "%VENV_PY%" scripts\start.py full
    goto :end
)
if "%MODE%"=="4" (
    "%VENV_PY%" scripts\start.py
    goto :end
)
if "%MODE%"=="5" (
    "%VENV_PY%" scripts\start.py train --steps 50
    goto :end
)

echo   无效选择，运行集成测试...
"%VENV_PY%" scripts\start.py test

:end
echo.
echo   退出。按任意键关闭...
pause >nul
