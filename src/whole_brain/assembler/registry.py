# -*- coding: utf-8 -*-
"""P499: 组件注册表壳

真正的实现已下沉到 common/L4_0_engines/system/component_registry.py。
本文件只是 re-export，保持向后兼容。
"""
# P499: 已下沉到 common/L4_0_engines/system/component_registry.py
from common.L4_0_engines.system.component_registry import (
    CognitiveComponentRegistry,
    get_component_registry,
)

__all__ = [
    "CognitiveComponentRegistry",
    "get_component_registry",
]
