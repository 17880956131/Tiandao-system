"""
外部依赖适配器包

提供统一的外部依赖管理接口，负责：
1. 检测依赖是否已安装
2. 提供安装建议或自动安装
3. 提供 mock 实现（[规则R 2026-10-08] 设计即模拟：仅显式 enable_mock_mode 启用；
   未显式启用且依赖缺失时抛 ImportError 显式报错，不自动降级模拟）
4. 统一导入接口
"""

from pathlib import Path

# 确保包可以被导入
_current_dir = Path(__file__).parent
if not (_current_dir / "__init__.py").exists():
    with open(_current_dir / "__init__.py", "w") as f:
        f.write('# 外部依赖适配器包\n')
