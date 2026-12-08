"""
PyTorch 适配器

提供统一的 PyTorch 导入接口，支持：
1. 自动检测 PyTorch 是否已安装
2. 未安装时给出安装提示
3. [规则R 2026-10-08] Mock 模式（PyTorchMock）为「设计即模拟」：仅当显式调用
   enable_mock_mode() 才启用，用于测试环境/轻量计算；未显式启用且 torch 不可用
   时抛 ImportError（显式报错，不自动降级模拟）
4. 统一导入接口
"""

import sys
import warnings
from typing import Optional, Any

# 全局状态
_torch_available = None
_torch_module = None
_mock_mode = False


import logging
_logger = logging.getLogger(__name__)
def check_torch_available() -> bool:
    """检查 PyTorch 是否可用"""
    global _torch_available
    
    if _torch_available is not None:
        return _torch_available
    
    try:
        import torch
        _torch_available = True
        return True
    except ImportError:
        _torch_available = False
        return False


def get_torch_install_command() -> str:
    """获取 PyTorch 安装命令"""
    return "pip install torch torchvision torchaudio"


def enable_mock_mode():
    """启用 Mock 模式（使用 NumPy 模拟部分 PyTorch 功能）"""
    global _mock_mode
    _mock_mode = True


def is_mock_mode() -> bool:
    """检查是否处于 Mock 模式"""
    return _mock_mode


class PyTorchMock:
    """
    PyTorch Mock 实现
    
    提供部分 PyTorch 功能的模拟实现，用于：
    1. 测试环境
    2. PyTorch 未安装时的降级模式
    3. 轻量级计算场景
    """
    
    def __init__(self):
        self._warn = True
        # 尝试导入 NumPy 作为后端
        try:
            import numpy as np
            self._backend = "numpy"
            self._np = np
        except ImportError:
            self._backend = "list"
            self._np = None
    
    def _warn_once(self):
        """只警告一次"""
        if self._warn:
            warnings.warn(
                "使用 PyTorch Mock 模式，部分功能不可用。"
                "请安装 PyTorch: " + get_torch_install_command(),
                RuntimeWarning,
                stacklevel=2
            )
            self._warn = False
    
    # 常用常量
    @property
    def float32(self):
        self._warn_once()
        return "float32"
    
    @property
    def float64(self):
        self._warn_once()
        return "float64"
    
    @property
    def int32(self):
        self._warn_once()
        return "int32"
    
    @property
    def int64(self):
        self._warn_once()
        return "int64"
    
    # 张量创建
    def tensor(self, data, **kwargs):
        self._warn_once()
        if self._backend == "numpy":
            return self._np.array(data)
        return list(data)
    
    def zeros(self, *size, **kwargs):
        self._warn_once()
        if self._backend == "numpy":
            return self._np.zeros(size)
        # 简化：只处理1D
        if len(size) == 1:
            return [0.0] * size[0]
        return []
    
    def ones(self, *size, **kwargs):
        self._warn_once()
        if self._backend == "numpy":
            return self._np.ones(size)
        if len(size) == 1:
            return [1.0] * size[0]
        return []
    
    def randn(self, *size, **kwargs):
        self._warn_once()
        import random
        if len(size) == 1:
            return [random.gauss(0, 1) for _ in range(size[0])]
        return []
    
    # 张量操作
    def cat(self, tensors, dim=0):
        self._warn_once()
        # 简化：只处理1D
        result = []
        for t in tensors:
            result.extend(t if hasattr(t, '__iter__') else [t])
        return result
    
    def stack(self, tensors, dim=0):
        self._warn_once()
        return list(tensors)
    
    # 神经网络层（简化）
    class nn:
        """模拟 torch.nn 模块"""
        
        class Module:
            """模拟 torch.nn.Module"""
            def __init__(self):
                self.training = True
            
            def forward(self, *args, **kwargs):
                raise NotImplementedError()
            
            def __call__(self, *args, **kwargs):
                return self.forward(*args, **kwargs)
            
            def parameters(self):
                return []
            
            def to(self, device):
                return self
            
            def eval(self):
                self.training = False
                return self
            
            def train(self):
                self.training = True
                return self
        
        class Linear(Module):
            """模拟 torch.nn.Linear"""
            def __init__(self, in_features, out_features):
                super().__init__()
                self.in_features = in_features
                self.out_features = out_features
            
            def forward(self, x):
                # 简化：返回随机输出
                if hasattr(x, '__iter__'):
                    return [0.0] * self.out_features
                return 0.0
        
        class ReLU(Module):
            """模拟 torch.nn.ReLU"""
            def forward(self, x):
                if hasattr(x, '__iter__'):
                    return [max(0, v) for v in x]
                return max(0, x)
        
        class Sequential(Module):
            """模拟 torch.nn.Sequential"""
            def __init__(self, *layers):
                super().__init__()
                self.layers = layers
            
            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x
    
    # 优化器（简化）
    class optim:
        """模拟 torch.optim 模块"""
        
        class SGD:
            """模拟 torch.optim.SGD"""
            def __init__(self, params, lr=0.01):
                self.params = params
                self.lr = lr
            
            def zero_grad(self):
                pass
            
            def step(self):
                pass
        
        class Adam:
            """模拟 torch.optim.Adam"""
            def __init__(self, params, lr=0.001):
                self.params = params
                self.lr = lr
            
            def zero_grad(self):
                pass
            
            def step(self):
                pass
    
    # 设备
    @property
    def cuda(self):
        self._warn_once()
        return self._MockCuda()
    
    class _MockCuda:
        @staticmethod
        def is_available():
            return False
        
        @staticmethod
        def device_count():
            return 0
    
    @property
    def device(self):
        self._warn_once()
        return "cpu"
    
    def get_device(self):
        return "cpu"


def get_torch():
    """
    获取 PyTorch 模块
    
    Returns:
        如果 PyTorch 已安装，返回 torch 模块
        如果未安装但启用了 mock 模式，返回 PyTorchMock 实例
        如果未安装且未启用 mock 模式，抛出 ImportError
    
    Raises:
        ImportError: PyTorch 未安装且未启用 mock 模式
    """
    global _torch_module
    
    # 如果已缓存，直接返回
    if _torch_module is not None:
        return _torch_module
    
    # 尝试导入真实 PyTorch
    if check_torch_available():
        import torch
        _torch_module = torch
        return torch
    
    # PyTorch 不可用
    if is_mock_mode():
        # 使用 Mock
        _torch_module = PyTorchMock()
        return _torch_module
    else:
        # 抛出错误，并给出安装提示
        raise ImportError(
            "PyTorch 未安装。\n"
            f"安装命令: {get_torch_install_command()}\n"
            "或者启用 Mock 模式: common.L3_0_base.L0_0_adapters.external.torch_adapter.enable_mock_mode()"
        )


# 导出的便捷接口
def tensor(data, **kwargs):
    """创建张量"""
    torch = get_torch()
    return torch.tensor(data, **kwargs)


def zeros(*size, **kwargs):
    """创建全0张量"""
    torch = get_torch()
    return torch.zeros(*size, **kwargs)


def ones(*size, **kwargs):
    """创建全1张量"""
    torch = get_torch()
    return torch.ones(*size, **kwargs)


# 版本信息
__version__ = "0.1.0-mock" if is_mock_mode() else "unknown"

# 自动检测并导出 PyTorch 的所有属性（如果可用）
try:
    torch = get_torch()
    # 导出 PyTorch 的所有公开属性
    import torch as _torch
    for _attr in dir(_torch):
        if not _attr.startswith('_'):
            globals()[_attr] = getattr(_torch, _attr)
except Exception as e:
    _logger.debug("模块操作失败: %s", e)
