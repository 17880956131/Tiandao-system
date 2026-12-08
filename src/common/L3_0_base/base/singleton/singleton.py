# -*- coding: utf-8 -*-
"""
Singleton & LazyModuleLoader 基类（兼容层）

注：纯工具实现已下沉到L2层：
    common.L2_0_tools.tools_core.singleton
    本文件只做兼容导入，保持原来的import路径不变
"""
from common.L2_0_tools.tools_core.singleton import (
    SingletonMeta,
    BaseSingleton,
    LazyModuleLoader,
)

# 保持原来的导出不变，兼容所有import路径
__all__ = [
    "SingletonMeta",
    "BaseSingleton",
    "LazyModuleLoader",
]
