"""
NumPy 适配器

提供统一的 NumPy 导入接口，支持：
1. 自动检测 NumPy 是否已安装
2. 未安装时给出安装提示
3. [规则R 2026-10-08] Mock 模式为「设计即模拟」：仅显式启用（enable_mock_mode()）
   时提供标准库模拟；未显式启用且 numpy 不可用时抛 ImportError（不自动降级）
4. 统一导入接口
"""

import sys
import warnings
from typing import Optional, Any

# 全局状态
_numpy_available = None
_numpy_module = None
_mock_mode = False


import logging
_logger = logging.getLogger(__name__)
def check_numpy_available() -> bool:
    """检查 NumPy 是否可用"""
    global _numpy_available
    
    if _numpy_available is not None:
        return _numpy_available
    
    try:
        import numpy as np
        _numpy_available = True
        return True
    except ImportError:
        _numpy_available = False
        return False


def get_numpy_install_command() -> str:
    """获取 NumPy 安装命令"""
    return "pip install numpy"


def enable_mock_mode():
    """启用 Mock 模式（使用标准库模拟部分 NumPy 功能）"""
    global _mock_mode
    _mock_mode = True


def is_mock_mode() -> bool:
    """检查是否处于 Mock 模式"""
    return _mock_mode


class NumPyMock:
    """
    NumPy Mock 实现
    
    提供部分 NumPy 功能的模拟实现，用于：
    1. 测试环境
    2. NumPy 未安装时的降级模式
    3. 轻量级计算场景
    """
    
    def __init__(self):
        self._warn = True
    
    def _warn_once(self):
        """只警告一次"""
        if self._warn:
            warnings.warn(
                "使用 NumPy Mock 模式，部分功能不可用。"
                "请安装 NumPy: pip install numpy",
                RuntimeWarning,
                stacklevel=2
            )
            self._warn = False
    
    # 常用常量
    @property
    def pi(self):
        self._warn_once()
        return 3.141592653589793
    
    @property
    def e(self):
        self._warn_once()
        return 2.718281828459045
    
    # 常用函数（简化实现）
    def array(self, data, **kwargs):
        self._warn_once()
        return list(data)
    
    def zeros(self, shape, **kwargs):
        self._warn_once()
        if isinstance(shape, int):
            return [0.0] * shape
        elif isinstance(shape, tuple):
            # 简化：只处理1D和2D
            if len(shape) == 1:
                return [0.0] * shape[0]
            elif len(shape) == 2:
                return [[0.0] * shape[1] for _ in range(shape[0])]
        return []
    
    def ones(self, shape, **kwargs):
        self._warn_once()
        if isinstance(shape, int):
            return [1.0] * shape
        elif isinstance(shape, tuple):
            if len(shape) == 1:
                return [1.0] * shape[0]
            elif len(shape) == 2:
                return [[1.0] * shape[1] for _ in range(shape[0])]
        return []
    
    def mean(self, a, **kwargs):
        self._warn_once()
        if hasattr(a, '__iter__'):
            return sum(a) / len(a)
        return a
    
    def std(self, a, **kwargs):
        self._warn_once()
        # 简化：返回0
        return 0.0
    
    def max(self, a, **kwargs):
        self._warn_once()
        if hasattr(a, '__iter__'):
            return max(a)
        return a
    
    def min(self, a, **kwargs):
        self._warn_once()
        if hasattr(a, '__iter__'):
            return min(a)
        return a
    
    def abs(self, a, **kwargs):
        self._warn_once()
        if hasattr(a, '__iter__'):
            return [abs(x) for x in a]
        return abs(a)
    
    def sqrt(self, a, **kwargs):
        self._warn_once()
        import math
        if hasattr(a, '__iter__'):
            return [math.sqrt(x) for x in a]
        return math.sqrt(a)
    
    def exp(self, a, **kwargs):
        self._warn_once()
        import math
        if hasattr(a, '__iter__'):
            return [math.exp(x) for x in a]
        return math.exp(a)
    
    def dot(self, a, b):
        self._warn_once()
        # 简化：只处理1D数组
        if len(a) == len(b):
            return sum(x * y for x, y in zip(a, b))
        raise ValueError("数组长度不匹配")
    
    def reshape(self, a, shape):
        self._warn_once()
        # 简化：返回list
        return list(a)
    
    def transpose(self, a, axes=None):
        self._warn_once()
        # 简化：返回list
        return list(a)
    
    # 随机数生成
    @property
    def random(self):
        self._warn_once()
        import random
        return random
    
    # 线性代数
    @property
    def linalg(self):
        self._warn_once()
        return self._MockLinalg()
    
    class _MockLinalg:
        def norm(self, a, ord=None):
            # 简化：返回长度
            if hasattr(a, '__iter__'):
                return sum(x**2 for x in a) ** 0.5
            return abs(a)


def get_numpy():
    """
    获取 NumPy 模块
    
    Returns:
        如果 NumPy 已安装，返回 numpy 模块
        如果未安装但启用了 mock 模式，返回 NumPyMock 实例
        如果未安装且未启用 mock 模式，抛出 ImportError
    
    Raises:
        ImportError: NumPy 未安装且未启用 mock 模式
    """
    global _numpy_module
    
    # 如果已缓存，直接返回
    if _numpy_module is not None:
        return _numpy_module
    
    # 尝试导入真实 NumPy
    if check_numpy_available():
        import numpy as np
        _numpy_module = np
        return np
    
    # NumPy 不可用
    if is_mock_mode():
        # 使用 Mock
        _numpy_module = NumPyMock()
        return _numpy_module
    else:
        # 抛出错误，并给出安装提示
        raise ImportError(
            "NumPy 未安装。\n"
            f"安装命令: {get_numpy_install_command()}\n"
            "或者启用 Mock 模式: common.L3_0_base.L0_0_adapters.external.numpy_adapter.enable_mock_mode()"
        )


# 导出的便捷接口
def array(data, **kwargs):
    """创建数组"""
    np = get_numpy()
    return np.array(data, **kwargs)


def zeros(shape, **kwargs):
    """创建全0数组"""
    np = get_numpy()
    return np.zeros(shape, **kwargs)


def ones(shape, **kwargs):
    """创建全1数组"""
    np = get_numpy()
    return np.ones(shape, **kwargs)


def mean(a, **kwargs):
    """计算均值"""
    np = get_numpy()
    return np.mean(a, **kwargs)


def std(a, **kwargs):
    """计算标准差"""
    np = get_numpy()
    return np.std(a, **kwargs)


# 版本信息
__version__ = "0.1.0-mock" if is_mock_mode() else "unknown"

# 自动检测并导出 NumPy 的所有属性（如果可用）
try:
    np = get_numpy()
    # 导出 NumPy 的所有公开属性
    import numpy as _np
    for _attr in dir(_np):
        if not _attr.startswith('_'):
            globals()[_attr] = getattr(_np, _attr)
except Exception as e:
    _logger.debug("模块操作失败: %s", e)
