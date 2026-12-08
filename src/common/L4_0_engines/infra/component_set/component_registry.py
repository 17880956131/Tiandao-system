# -*- coding: utf-8 -*-
"""[FORWARD] 原位置转发层 (status: forward)

真实现已下沉到共享层:
    common.L3_0_base.base.registry.component_registry

本文件仅 re-export，保持既有 import 路径向后兼容，不得在此写业务逻辑。
下沉依据: P585 S0 — C 类跨域基础设施不进训练图，下沉 L3_0_base 共享层复用。
"""
from __future__ import annotations

from common.L3_0_base.base.registry.component_registry import *  # noqa: F401,F403
from common.L3_0_base.base.registry.component_registry import (  # noqa: F401
    ComponentRegistry,
    component,
    AutoWireBootstrapper,
    discover_all_components,
    ComponentEntry,
)

__all__ = [
    'ComponentRegistry',
    'component',
    'AutoWireBootstrapper',
    'discover_all_components',
    'ComponentEntry',
]
