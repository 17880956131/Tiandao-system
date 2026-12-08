#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一导入模块 — 整合所有核心模块的便捷导入接口

迁移后路径对照:
  systems.tiandao.L5_0_core.tools       → common.L5_2_services.claw_tool
  systems.tiandao.L5_0_core.security    → common.L5_0_core.security
  systems.tiandao.L5_2_services.command → common.L5_2_services.command
  systems.tiandao.L5_0_core.path_resolver → common.L2_0_tools.path.resolver
  systems.tiandao.L5_0_core.module_id   → common.L4_0_engines.infra.module_id
  systems.tiandao.L4_1_models           → common.L4_1_models.neural.subspace
"""

import logging

_logger = logging.getLogger(__name__)

# ==================== 安全模块 ====================
try:
    from common.L4_0_engines.safety.real.time.security import (
        AISecurityDefenseCore,
        AIThreatAlertSystem,
        ModelIntegrityVerifier,
        AIBehaviorAnalyzer,
        ThreatLevel,
        AttackType
    )
except ImportError:
    _logger.debug("安全模块导入跳过")

# ==================== 命令模块 ====================
try:
    from common.L5_2_services.command import CommandSystem
except ImportError:
    _logger.debug("命令模块导入跳过")

# ==================== 路径管理模块 ====================
try:
    from common.L2_0_tools.path.resolver import (
        PathResolver,
        PathInjector,
        get_resolver,
        resolve_path,
        get_configs_path
    )
except ImportError:
    _logger.debug("路径管理模块导入跳过")

# ==================== 模块ID系统 ====================
try:
    from common.L4_0_engines.infra.module_id import (
        MID,
        ModuleType,
        ModuleRegistry,
        get_registry,
        mid_register,
        mid_import,
        FUNCTION_ALIASES
    )
except ImportError:
    _logger.debug("模块ID系统导入跳过")

# ==================== 模型模块 ====================
try:
    from common.L4_1_models.neural.subspace import (
        UniversalSubspace,
        SubspaceAlignment
    )
except ImportError:
    _logger.debug("模型模块导入跳过")

# ==================== 工具模块 ====================
try:
    from common.L5_2_services.claw_tool.core import (
        ToolRegistry,
        ToolSystem,
        ToolFactory,
        CodeRunner,
        LRUCache,
        BaseTool,
        FunctionTool
    )
except ImportError:
    _logger.debug("工具模块导入跳过")


# ==================== 版本信息 ====================
__version__ = "3.0.0"
__all__ = [
    # 安全系统
    'AISecurityDefenseCore', 'AIThreatAlertSystem',
    'ModelIntegrityVerifier', 'AIBehaviorAnalyzer',
    'ThreatLevel', 'AttackType',
    # 命令系统
    'CommandSystem',
    # 路径系统
    'PathResolver', 'PathInjector', 'get_resolver',
    'resolve_path', 'get_configs_path',
    # 模块ID系统
    'MID', 'ModuleType', 'ModuleRegistry',
    'get_registry', 'mid_register', 'mid_import', 'FUNCTION_ALIASES',
    # 模型系统
    'UniversalSubspace', 'SubspaceAlignment',
    # 工具系统
    'ToolRegistry', 'ToolSystem', 'ToolFactory', 'CodeRunner',
    'LRUCache', 'BaseTool', 'FunctionTool',
]
