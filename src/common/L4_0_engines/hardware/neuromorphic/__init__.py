# -*- coding: utf-8 -*-
"""神经形态计算包（CNP 中央神经处理器 阶段0）。

对外导出硬件可映射的神经数据流图 IR 及其构建器：
    NeuralDataflowGraph / NeuralNode / SynapticEdge  —— IR 数据结构
    NeuralGraphBuilder                              —— 配置驱动的 IR 构建器
    NeuromorphicBackend / get_backend               —— 后端占位接口（阶段0预留）
"""

from common.L4_0_engines.hardware.neuromorphic.neural_graph_ir import (
    NeuralDataflowGraph,
    NeuralNode,
    SynapticEdge,
    NODE_REGION,
    NODE_LIF,
    NODE_ADAPTIVE_LIF,
    NODE_SPIKE_ENCODER,
    NODE_STDP,
    NODE_SPIKING_MODEL,
    NODE_LIQUID,
    NODE_MODULE,
    EDGE_SYNAPSE,
    EDGE_DATA_FLOW,
    EDGE_FEEDBACK,
    PRIMITIVE_KINDS,
    LIF_PARAM_KEYS,
)
from common.L4_0_engines.hardware.neuromorphic.neural_graph_builder import (
    NeuralGraphBuilder,
    build_whole_brain_graph,
    classify_primitive,
)
from common.L4_0_engines.hardware.neuromorphic.backend import (
    NeuromorphicBackend,
    get_backend,
)

__all__ = [
    "NeuralGraphBuilder",
    "build_whole_brain_graph",
    "classify_primitive",
    "NeuromorphicBackend",
    "get_backend",
    "NeuralDataflowGraph",
    "NeuralNode",
    "SynapticEdge",
    "NODE_REGION",
    "NODE_LIF",
    "NODE_ADAPTIVE_LIF",
    "NODE_SPIKE_ENCODER",
    "NODE_STDP",
    "NODE_SPIKING_MODEL",
    "NODE_LIQUID",
    "NODE_MODULE",
    "EDGE_SYNAPSE",
    "EDGE_DATA_FLOW",
    "EDGE_FEEDBACK",
    "PRIMITIVE_KINDS",
    "LIF_PARAM_KEYS",
]
