"""
外部依赖导入钩子（Import Hook）

自动将 `import numpy` 或 `import torch` 重定向到 adapters 层，
提供优雅的依赖管理和降级处理。
"""

import sys
import importlib
import importlib.abc
from importlib.abc import MetaPathFinder, Loader
from typing import Optional, List

# 全局状态
_hook_installed = False
_original_import = None


class ExternalDependencyFinder(MetaPathFinder):
    """
    外部依赖查找器
    
    当模块尝试导入 numpy, torch 等外部依赖时，
    自动重定向到 foundation.L0_0_adapters.external 中的适配器。
    """
    
    # 依赖映射：标准名称 -> adapter 路径
    DEPENDENCY_MAP = {
        'numpy': 'common.L0_0_adapters.external.numpy_adapter',
        'np': 'common.L0_0_adapters.external.numpy_adapter',
        'torch': 'common.L0_0_adapters.external.torch_adapter',
        'sklearn': 'common.L0_0_adapters.external.sklearn_adapter',
        'scipy': 'common.L0_0_adapters.external.scipy_adapter',
        'pandas': 'common.L0_0_adapters.external.pandas_adapter',
        'matplotlib': 'common.L0_0_adapters.external.matplotlib_adapter',
    }
    
    def find_module(self, fullname: str, path: Optional[str] = None) -> Optional[importlib.abc.Loader]:
        # 只处理顶层模块（如 'numpy', 'torch'）
        if '.' in fullname:
            # 子模块（如 'torch.nn'），检查顶层是否在映射中
            top_module = fullname.split('.')[0]
            if top_module in self.DEPENDENCY_MAP:
                # 重定向到适配器
                adapter_path = self.DEPENDENCY_MAP[top_module]
                return ExternalDependencyLoader(fullname, adapter_path)
            return None
        
        # 检查是否在依赖映射中
        if fullname in self.DEPENDENCY_MAP:
            adapter_path = self.DEPENDENCY_MAP[fullname]
            return ExternalDependencyLoader(fullname, adapter_path)
        
        return None


class ExternalDependencyLoader(Loader):
    """
    外部依赖加载器
    
    从 adapters 层加载适配器模块，并将其注入到 sys.modules，
    使后续的 `import numpy` 等语句返回适配器实例。
    """
    
    def __init__(self, fullname: str, adapter_path: str):
        self.fullname = fullname
        self.adapter_path = adapter_path
    
    def load_module(self, fullname: str) -> None:
        """
        加载模块
        
        1. 导入适配器模块
        2. 将适配器注入到 sys.modules[fullname]
        3. 返回适配器模块
        """
        if fullname in sys.modules:
            return sys.modules[fullname]
        
        try:
            # 导入适配器
            adapter_module = importlib.import_module(self.adapter_path)
            
            # 创建代理模块
            proxy_module = self._create_proxy_module(fullname, adapter_module)
            
            # 注入到 sys.modules
            sys.modules[fullname] = proxy_module
            
            # 同时注入到 adapters 的命名空间（避免重复导入）
            sys.modules[self.adapter_path] = adapter_module
            
            return proxy_module
            
        except ImportError as e:
            # 适配器本身导入失败
            raise ImportError(
                f"无法导入 {fullname}，且适配器 {self.adapter_path} 也导入失败。\n"
                f"原始错误: {e}\n"
                f"请安装依赖或启用 mock 模式。"
            )
    
    def _create_proxy_module(self, fullname: str, adapter_module) -> type(sys):
        """
        创建代理模块
        
        将适配器的属性映射到目标模块名，使 `import numpy as np; np.array()` 能正常工作。
        """
        import types
        
        # 创建新模块
        proxy = types.ModuleType(fullname)
        proxy.__file__ = f"<adapter:{self.adapter_path}>"
        proxy.__doc__ = f"Adapter for {fullname} (redirected from {self.adapter_path})"
        
        # 复制适配器的所有属性
        for attr_name in dir(adapter_module):
            if not attr_name.startswith('_'):
                setattr(proxy, attr_name, getattr(adapter_module, attr_name))
        
        # 特殊处理：如果适配器有 get_numpy 或 get_torch 函数，调用它获取真实模块
        if hasattr(adapter_module, f'get_{fullname}'):
            getter = getattr(adapter_module, f'get_{fullname}')
            try:
                real_module = getter()
                # 将真实模块的属性也复制过来（优先级更高）
                for attr_name in dir(real_module):
                    if not attr_name.startswith('_'):
                        setattr(proxy, attr_name, getattr(real_module, attr_name))
            except Exception as e:
                logger.debug("_create_proxy_module 操作失败: %s", e)  # 获取真实模块失败，使用适配器属性
        
        return proxy


def install_import_hook():
    """
    安装导入钩子
    
    将 ExternalDependencyFinder 添加到 sys.meta_path 的最前面，
    使其优先于其他查找器。
    """
    global _hook_installed
    
    if _hook_installed:
        return
    
    finder = ExternalDependencyFinder()
    sys.meta_path.insert(0, finder)
    _hook_installed = True
    
    import logging
    logger = logging.getLogger("ExternalDependencyHook")
    logger.info(f"✅ 外部依赖导入钩子已安装")
    logger.info(f"   依赖映射: {list(ExternalDependencyFinder.DEPENDENCY_MAP.keys())}")


def uninstall_import_hook():
    """
    卸载导入钩子
    
    从 sys.meta_path 中移除 ExternalDependencyFinder。
    """
    global _hook_installed
    
    if not _hook_installed:
        return
    
    # 查找并移除
    for i, finder in enumerate(sys.meta_path):
        if isinstance(finder, ExternalDependencyFinder):
            sys.meta_path.pop(i)
            break
    
    _hook_installed = False


def is_hook_installed() -> bool:
    """检查钩子是否已安装"""
    for finder in sys.meta_path:
        if isinstance(finder, ExternalDependencyFinder):
            return True
    return False


def add_dependency_mapping(original: str, adapter: str):
    """
    添加新的依赖映射
    
    Args:
        original: 原始模块名（如 'tensorflow'）
        adapter: 适配器路径（如 'common.L0_0_adapters.external.tensorflow_adapter'）
    """
    ExternalDependencyFinder.DEPENDENCY_MAP[original] = adapter


# 自动安装钩子（当模块被导入时）
# 注意：默认不自动安装，避免覆盖已安装的 numpy/torch 等库
# 如需启用，请显式调用 install_import_hook()
# install_import_hook()

# 导出
__all__ = [
    'install_import_hook',
    'uninstall_import_hook',
    'is_hook_installed',
    'add_dependency_mapping',
    'ExternalDependencyFinder',
    'ExternalDependencyLoader',
]
