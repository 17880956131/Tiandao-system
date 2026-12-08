#!/bin/bash
# 天道系统配置验证快捷脚本
# 用法: ./validate.sh

echo "============================================================"
echo "天道系统配置验证"
echo "============================================================"
echo ""

# 切换到脚本所在目录
cd "$(dirname "$0")"

# 运行验证脚本
python scripts/validate_configs.py

echo ""
echo "============================================================"
echo "提示:"
echo "  - 如需修复错误，运行: python scripts/disable_invalid_modules.py"
echo "  - 完整系统验证: python scripts/validate_system_config.py"
echo "============================================================"
