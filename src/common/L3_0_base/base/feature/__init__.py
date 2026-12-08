# -*- coding: utf-8 -*-
"""
功能装配系统基类子包

提供组件、功能、拓扑和注册表的基础抽象。
"""

from .base_component import BaseComponent, IOSpec, ComponentSpec
from .base_feature import BaseFeature
from .base_orchestrator import (
    BaseSkillOrchestrator,
    OrchestrationMode,
    CollaborationType,
)
from .topology import (
    TopologyType,
    TopologyNode,
    TopologyEdge,
    FeatureTopology,
)
from .registry import BaseComponentRegistry

__all__ = [
    "BaseComponent",
    "IOSpec",
    "ComponentSpec",
    "BaseFeature",
    "BaseSkillOrchestrator",
    "OrchestrationMode",
    "CollaborationType",
    "TopologyType",
    "TopologyNode",
    "TopologyEdge",
    "FeatureTopology",
    "BaseComponentRegistry",
]
