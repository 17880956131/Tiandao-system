# -*- coding: utf-8 -*-
"""
拓扑结构数据结构

定义功能装配系统中的拓扑类型、节点、边和整体拓扑结构。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


class TopologyType(Enum):
    sequential = "sequential"
    parallel = "parallel"
    graph = "graph"
    parallel_with_fusion = "parallel_with_fusion"


@dataclass
class TopologyNode:
    name: str
    component_type: str
    config: Dict[str, Any] = field(default_factory=dict)
    input_names: List[str] = field(default_factory=list)
    output_names: List[str] = field(default_factory=list)


@dataclass
class TopologyEdge:
    source: str
    target: str
    source_output: str = "output"
    target_input: str = "input"


@dataclass
class FeatureTopology:
    topology_type: TopologyType
    nodes: List[TopologyNode] = field(default_factory=list)
    edges: List[TopologyEdge] = field(default_factory=list)
    input_node: Optional[str] = None
    output_node: Optional[str] = None

    def get_node(self, name: str) -> Optional[TopologyNode]:
        for node in self.nodes:
            if node.name == name:
                return node
        return None

    def add_node(self, node: TopologyNode) -> None:
        if self.get_node(node.name) is not None:
            raise ValueError(f"节点已存在: {node.name}")
        self.nodes.append(node)

    def add_edge(self, edge: TopologyEdge) -> None:
        self.edges.append(edge)

    def get_input_edges(self, node_name: str) -> List[TopologyEdge]:
        return [e for e in self.edges if e.target == node_name]

    def get_output_edges(self, node_name: str) -> List[TopologyEdge]:
        return [e for e in self.edges if e.source == node_name]

    def topological_sort(self) -> List[str]:
        in_degree: Dict[str, int] = {node.name: 0 for node in self.nodes}
        adjacency: Dict[str, List[str]] = {node.name: [] for node in self.nodes}

        for edge in self.edges:
            adjacency[edge.source].append(edge.target)
            in_degree[edge.target] += 1

        queue = [name for name, degree in in_degree.items() if degree == 0]
        result: List[str] = []

        while queue:
            current = queue.pop(0)
            result.append(current)
            for neighbor in adjacency[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(result) != len(self.nodes):
            raise ValueError("拓扑结构中存在循环依赖")

        return result
