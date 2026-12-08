@echo off
REM ============================================================================
REM 天道系统 - 健康检查脚本
REM ============================================================================

cd /d "%~dp0"

echo.
echo ============================================================================
echo              天道系统 - 健康检查
echo ============================================================================
echo.

set PASSED=0
set TOTAL=7

REM 1. Python
set /a TOTAL+=1
echo [检查 1/7] Python环境...
python --version >nul 2>&1
if not errorlevel 1 (
    echo     [成功] Python可用
    set /a PASSED+=1
) else (
    echo     [失败] Python未安装
)

REM 2. numpy
set /a TOTAL-=1
set /a TOTAL+=1
echo [检查 2/7] numpy...
python -c "import numpy; print(numpy.__version__)" >nul 2>&1
if not errorlevel 1 (
    for /f %%v in ('python -c "import numpy; print(numpy.__version__)"') do echo     [成功] numpy v%%v
    set /a PASSED+=1
) else (
    echo     [失败] numpy未安装
)

REM 3. pillow
set /a TOTAL+=1
echo [检查 3/7] pillow...
python -c "import PIL; print(PIL.__version__)" >nul 2>&1
if not errorlevel 1 (
    for /f %%v in ('python -c "import PIL; print(PIL.__version__)"') do echo     [成功] pillow v%%v
    set /a PASSED+=1
) else (
    echo     [失败] pillow未安装
)

REM 4. pyautogui
set /a TOTAL+=1
echo [检查 4/7] pyautogui...
python -c "import pyautogui" >nul 2>&1
if not errorlevel 1 (
    echo     [成功] pyautogui已安装
    set /a PASSED+=1
) else (
    echo     [失败] pyautogui未安装
)

REM 5. 核心模块
set /a TOTAL+=1
echo [检查 5/7] 核心模块...
set SRC_PATH=%~dp0..\src
python -c "import sys; sys.path.insert(0, r'%SRC_PATH%'); from common.L1_0_definitions.version import VERSION; print('OK')" >nul 2>&1
if not errorlevel 1 (
    echo     [成功] 核心模块导入正常
    set /a PASSED+=1
) else (
    echo     [失败] 核心模块导入失败
)

REM 6. 测试脚本
set /a TOTAL+=1
echo [检查 6/7] 测试脚本...
if exist "..\tests\common\L1_0_definitions\brand\test_brand_resolver.py" (
    echo     [成功] 测试脚本存在
    set /a PASSED+=1
) else (
    echo     [失败] 测试脚本不存在
)

REM 7. 启动脚本
set /a TOTAL+=1
echo [检查 7/7] 启动脚本...
if exist "start.bat" (
    echo     [成功] 启动脚本存在
    set /a PASSED+=1
) else (
    echo     [失败] 启动脚本不存在
)

echo.
echo ============================================================================
echo              检查结果: %PASSED% / %TOTAL% 通过
echo ============================================================================
echo.

if %PASSED% LSS 5 (
    echo [状态] 需要配置
    echo 运行 start.bat 进行初始化
) else (
    echo [状态] 环境就绪
    echo 可以运行 start.bat 或 run_now.bat 启动系统
)

echo.
pause
