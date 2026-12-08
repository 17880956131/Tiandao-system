@echo off
chcp 65001 >nul
echo.
echo ========================================
echo   天道系统 - 监控工具
echo ========================================
echo.
echo 请选择:
echo   1. 快速查看 (一次性显示)
echo   2. 动态监控 (2秒刷新, 真实终端)
echo.
set /p choice="请输入选项 (1/2): "

cd /d "%~dp0"

if "%choice%"=="1" (
    echo.
    echo 正在加载快速查看...
    python health_check.py
) else if "%choice%"=="2" (
    echo.
    echo 正在启动动态监控...
    echo (按 Ctrl+C 退出)
    echo.
    python monitor_wall.py
) else (
    echo 无效选项
)

echo.
pause
