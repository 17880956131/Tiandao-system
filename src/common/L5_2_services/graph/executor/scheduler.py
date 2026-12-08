# -*- coding: utf-8 -*-
"""天道计算图执行引擎 - 调度相关模块

核心实现在 common.L4_0_engines.knowledge.graph.executor（L4 引擎层），
此模块提供 L5 服务层的 BaseModule 包装，供系统编排器统一管理。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L4_0_engines.knowledge.graph.executor import (
    GraphMemoryPlanner as _L4_GraphMemoryPlanner,
    SamplerPipeline as _L4_SamplerPipeline,
    PrecisionAdapter as _L4_PrecisionAdapter,
)
from .graph_executor_types import (
    ComputeNode,
    FreeBlock,
    MemoryBlock,
    PrecisionLevel,
    PrecisionProfile,
)


from common.L4_0_engines.knowledge.graph.executor import GraphMemoryPlanner


from common.L4_0_engines.knowledge.graph.executor import SamplerPipeline


from common.L4_0_engines.knowledge.graph.executor import PrecisionAdapter
