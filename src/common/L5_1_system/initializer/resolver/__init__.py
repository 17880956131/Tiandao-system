# -*- coding: utf-8 -*-
"""解析/依赖子模块 — 依赖解析 + 拓扑排序"""

from __future__ import annotations

from .dependency_resolver import DependencyResolver, DependencyResolutionError
from .sorter import auto_sort_steps

__all__ = [
    "DependencyResolver",
    "DependencyResolutionError",
    "auto_sort_steps",
]
