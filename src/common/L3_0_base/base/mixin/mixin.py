# -*- coding: utf-8 -*-
"""
模块 Mixin 基类 - 用于组合模式的 Mixin 基类

所有 Mixin 都继承 ModuleMixin，确保 Mixin 的设计一致性。
"""

from typing import Dict, Any


class ModuleMixin:
    """模块 Mixin 基类

    Mixin 用于为模块添加可选功能，通过多重继承组合使用。
    Mixin 不应该独立实例化，只能与 BaseModule 子类组合使用。

    用法:
        class MyModule(BaseModule, LoggingMixin, CacheMixin):
            pass

    Mixin 设计原则:
    1. 只提供方法，不存储状态（或通过 __dict__ 动态存储）
    2. 不定义 __init__（或兼容 super() 调用）
    3. 方法名使用前缀避免冲突（如 cache_*, log_*）
    """

    def _mixin_init(self, **kwargs):
        """Mixin 初始化钩子 - 子类可重写"""
        pass
