# -*- coding: utf-8 -*-
"""插件基类子包 — 提供 AlgorithmPlugin / PluginContext / 标准包装器"""
from common.L3_0_base.base.plugin.plugin import (
    PluginContext,
    AlgorithmPlugin,
)
from common.L3_0_base.base.plugin.wrappers import (
    SubprocessPluginWrapper,
    RemotePluginWrapper,
    _LazyPluginStub,
)

__all__ = [
    "PluginContext",
    "AlgorithmPlugin",
    "SubprocessPluginWrapper",
    "RemotePluginWrapper",
    "_LazyPluginStub",
]
