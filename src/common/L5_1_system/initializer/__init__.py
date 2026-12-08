# -*- coding: utf-8 -*-
"""
初始化组件模块 — v3.2 金字塔沉积重构

目录结构:
  resolver/       — 依赖解析 + 拓扑排序
  discovery/      — 模块发现 + 模块信息导入
  根目录(本文件)  — 核心基础设施(配置/错误/初始化/工厂/生命周期)
"""
from __future__ import annotations

# ── 根目录核心组件 ──
from .config_loader import ConfigLoader, ConfigError
from .error_handler import ErrorHandler, InitializationError
from .initializers import SystemInitializers
from .instance_factory import InstanceFactory, InstanceCreationError
from .lifecycle_manager import LifecycleManager

# ── 子目录沉积组件（向上聚合） ──
from .resolver import DependencyResolver, DependencyResolutionError, auto_sort_steps
from .discovery import ModuleDiscovery, ModuleInfo, ModuleImportError

__all__ = [
    # 根目录核心
    "ConfigLoader",
    "ConfigError",
    "ErrorHandler",
    "InitializationError",
    "SystemInitializers",
    "InstanceFactory",
    "InstanceCreationError",
    "LifecycleManager",
    # resolver 沉积
    "DependencyResolver",
    "DependencyResolutionError",
    "auto_sort_steps",
    # discovery 沉积
    "ModuleDiscovery",
    "ModuleInfo",
    "ModuleImportError",
]
