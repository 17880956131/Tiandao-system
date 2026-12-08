#!/bin/bash
# 天道系统 — Linux/macOS 跨平台启动脚本
# 自动检测项目路径，无需手动修改任何配置

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
export PYTHONPATH="$PROJECT_ROOT/src"
VENV_PY="$PROJECT_ROOT/.venv/bin/python"

echo "================================================================"
echo "  天道系统 — 跨平台启动 (Linux/macOS)  v2.1"
echo "================================================================"
echo "  项目根目录: $PROJECT_ROOT"
echo "  虚拟环境: $VENV_PY"
echo ""

# 1. 检查虚拟环境
if [ ! -f "$VENV_PY" ]; then
    echo "[错误] 未找到虚拟环境 python!"
    echo "       请先创建 .venv 并安装依赖: requirements/venv_lock.txt"
    exit 1
fi

PYTHON_VERSION=$("$VENV_PY" --version 2>&1)
echo "  Python版本: $PYTHON_VERSION"

# 2. 检查核心依赖
echo "[检查] 核心依赖..."
"$VENV_PY" -c "import numpy; print('  numpy', numpy.__version__)" 2>/dev/null || DEPS_MISSING=1
"$VENV_PY" -c "import flask; print('  flask OK')" 2>/dev/null || DEPS_MISSING=1
"$VENV_PY" -c "from PIL import Image; print('  Pillow OK')" 2>/dev/null || DEPS_MISSING=1

if [ -n "$DEPS_MISSING" ]; then
    echo ""
    echo "[警告] 部分核心依赖缺失，请安装:"
    echo "  $VENV_PY -m pip install -r requirements/venv_lock.txt"
    exit 1
fi

# 3. 初始化数据目录
mkdir -p "$PROJECT_ROOT/data/checkpoints"
mkdir -p "$PROJECT_ROOT/data/states"
mkdir -p "$PROJECT_ROOT/data/knowledge"
mkdir -p "$PROJECT_ROOT/data/weights"
mkdir -p "$PROJECT_ROOT/logs"

# 4. 选择启动模式
echo ""
echo "  请选择启动模式:"
echo "   [1] 集成测试 (编译+功能验证  ~60秒)"
echo "   [2] 启动诊断检测"
echo "   [3] 全链启动 (test → diagnose → start)"
echo "   [4] 直接启动系统 (start)"
echo "   [5] 训练模式 (train --steps 50)"
echo ""
read -p "> 输入数字[1-5]: " MODE

case "$MODE" in
    1) "$VENV_PY" "$SCRIPT_DIR/start.py" test ;;
    2) "$VENV_PY" "$SCRIPT_DIR/start.py" diagnose ;;
    3) "$VENV_PY" "$SCRIPT_DIR/start.py" full ;;
    4) "$VENV_PY" "$SCRIPT_DIR/start.py" ;;
    5) "$VENV_PY" "$SCRIPT_DIR/start.py" train --steps 50 ;;
    *) echo "  无效选择，运行集成测试..."
       "$VENV_PY" "$SCRIPT_DIR/start.py" test ;;
esac

echo ""
echo "  退出。"
