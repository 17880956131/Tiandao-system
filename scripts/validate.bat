@echo off
chcp 65001 >nul
echo ============================================================
echo 天道系统配置验证
echo ============================================================
echo.

REM 切换到项目根目录
cd /d %~dp0

REM 运行验证脚本
python scripts/validate_configs.py

echo.
echo ============================================================
echo 提示:
echo   - 如需修复错误，运行: python scripts/disable_invalid_modules.py
echo   - 完整系统验证: python scripts/validate_system_config.py
echo ============================================================
pause
