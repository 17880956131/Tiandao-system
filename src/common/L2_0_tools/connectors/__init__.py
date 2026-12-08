# -*- coding: utf-8 -*-
"""
通用连接算子层（common/L2_0_tools/connectors/）

连接 = 接线图(WHO/WHAT) + 变换逻辑(HOW)
本层只提供变换逻辑（HOW），接线图由配置驱动。

设计原则：
  - 每个算子剥离具体组件名，只做纯数学/逻辑变换
  - 新增连接优先复用已有算子；确无对应算子时才新增
  - 禁止为"某一对特定组件"创建专属算子
"""

from .ops.encode import encode_instances
from .ops.fuse import fuse_mean, fuse_weighted
from .ops.invoke import invoke_component, invoke_chain
from .group_loader import (
    WiringGroupLoader,
    WiringRule,
    FunctionalGroup,
    get_wiring_group_loader,
)
from .tool_integration import (
    ToolIntegrationLoader,
    get_tool_integration_loader,
)

__all__ = [
    # 通用算子（HOW）
    "encode_instances",
    "fuse_mean",
    "fuse_weighted",
    "invoke_component",
    "invoke_chain",
    # 配置驱动接线组（WHO→WHO）
    "WiringGroupLoader",
    "WiringRule",
    "FunctionalGroup",
    "get_wiring_group_loader",
    # 配置驱动工具集成（A 轨：*/integration.py → 配置）
    "ToolIntegrationLoader",
    "get_tool_integration_loader",
]
