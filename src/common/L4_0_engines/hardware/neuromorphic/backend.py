# -*- coding: utf-8 -*-
"""CNP 阶段0：神经形态后端占位接口（硬件无关）

职责：
    定义「神经数据流图 IR → 硬件后端」的消费契约，作为阶段1(FPGA/CGRA)、
    阶段2(ASIC) 以及 CAL `neuromorphic` 后端的预留接口。

    当前为占位实现：不执行任何硬件操作，但 `compile()` 会做真实的静态映射规划
    （IR 校验 + 原语支持性核对 + 指纹），产物可被上层检查，便于后续阶段对表。
    真正的编译/执行在阶段1落地；未实现能力按 L8 返回 None（不抛异常）。

契约：
    capabilities()  后端能力（支持的原语类型、是否已实现）
    supports(kind)  是否支持某神经原语节点类型
    compile(graph)  IR → 静态映射规划（占位阶段返回规划字典，不产出硬件产物）
    run(artifact)   执行后端产物（占位阶段返回 None，L8）
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule
from common.L4_0_engines.hardware.neuromorphic.neural_graph_ir import (
    PRIMITIVE_KINDS,
    NeuralDataflowGraph,
)


class NeuromorphicBackend(BaseModule):
    """神经形态后端占位基类。"""

    BACKEND_NAME = "neuromorphic"
    IMPLEMENTED = False

    def __init__(self, name: str = None, config: Dict[str, Any] = None,
                 supported_kinds: Optional[List[str]] = None):
        super().__init__(name=name or self.BACKEND_NAME, config=config)
        self._supported_kinds = (list(supported_kinds)
                                 if supported_kinds else list(PRIMITIVE_KINDS))

    def capabilities(self) -> Dict[str, Any]:
        return {
            "backend": self.BACKEND_NAME,
            "implemented": self.IMPLEMENTED,
            "supported_kinds": list(self._supported_kinds),
        }

    def supports(self, kind: str) -> bool:
        return str(kind) in self._supported_kinds

    def compile(self, graph: Optional[NeuralDataflowGraph]) -> Optional[Dict[str, Any]]:
        """IR → 静态映射规划；占位阶段不产出可执行产物（返回规划字典）。"""
        if graph is None:
            return None
        report = graph.validate() or {}
        unsupported = [n.node_id for n in graph.nodes.values()
                       if getattr(n, "is_primitive", False) and not self.supports(n.kind)]
        mappable = sum(1 for n in graph.nodes.values()
                       if getattr(n, "is_primitive", False) and getattr(n, "mappable", False))
        return {
            "target": self.BACKEND_NAME,
            "implemented": self.IMPLEMENTED,
            "graph_id": getattr(graph, "graph_id", ""),
            "fingerprint": graph.fingerprint(),
            "node_count": len(graph.nodes),
            "primitive_count": sum(1 for n in graph.nodes.values()
                                   if getattr(n, "is_primitive", False)),
            "mappable_primitives": mappable,
            "unsupported_kinds": sorted({n.kind for n in graph.nodes.values()
                                         if getattr(n, "is_primitive", False)
                                         and not self.supports(n.kind)}),
            "unsupported_nodes": unsupported,
            "validate_ok": bool(report.get("ok")),
        }

    def run(self, artifact: Any, inputs: Any = None) -> Optional[Any]:
        """执行后端产物；占位阶段返回 None（L8，不抛异常）。"""
        return None


def get_backend(name: str = "neuromorphic") -> NeuromorphicBackend:
    """按名获取神经形态后端（当前仅占位实现）。"""
    return NeuromorphicBackend(name=name)


__all__ = ["NeuromorphicBackend", "get_backend"]
