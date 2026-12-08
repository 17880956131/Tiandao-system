# -*- coding: utf-8 -*-
"""L5_0_core/plugin/core.py — re-export 壳

基类 PluginContext / AlgorithmPlugin 与标准包装器
(SubprocessPluginWrapper / RemotePluginWrapper / _LazyPluginStub)
已下沉到 L3_0_foundation/base/plugin/，本文件仅做向后兼容 re-export。
"""
from __future__ import annotations

from common.L4_0_engines.plugins.strip.rcnn.plugin import (
    PluginContext,
    AlgorithmPlugin,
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
