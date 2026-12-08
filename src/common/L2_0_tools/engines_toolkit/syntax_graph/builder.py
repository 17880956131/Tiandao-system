from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

from typing import Dict, List, Optional, Set, Any
from collections import defaultdict, deque

from common.L1_0_definitions.types.python.syntax.graph.types import (
    SyntaxNode,
    SyntaxEdge,
    CompositionPath,
    _SYNTAX_NODES,
    _SYNTAX_EDGES,
    CONCEPT_TO_NODES,
)


class PythonSyntaxGraph(ToolBase):
    """
    Python 语法知识图谱 — 将 Python 的语法结构建模为有向图。

    节点 = 语法元素 (def, for, if, return, assign, lambda, ...)
    边 = 组合规则 (函数体包含循环, 循环体包含判断, 判断返回, ...)

    通过图上的路径搜索，可以从概念规格推导出对应的代码结构，
    实现比模板匹配更灵活的"语法组合生成"。
    """

    def __init__(self):
        self._nodes: Dict[str, SyntaxNode] = dict(_SYNTAX_NODES)
        self._edges: List[SyntaxEdge] = list(_SYNTAX_EDGES)
        self._adjacency: Dict[str, List[SyntaxEdge]] = defaultdict(list)
        self._reverse_adjacency: Dict[str, List[SyntaxEdge]] = defaultdict(list)
        self._build_index()

    def _build_index(self):
        self._adjacency.clear()
        self._reverse_adjacency.clear()
        for edge in self._edges:
            self._adjacency[edge.from_node].append(edge)
            self._reverse_adjacency[edge.to_node].append(edge)

    @property
    def nodes(self) -> Dict[str, SyntaxNode]:
        return self._nodes

    @property
    def edges(self) -> List[SyntaxEdge]:
        return self._edges

    @property
    def adjacency(self) -> Dict[str, List[SyntaxEdge]]:
        return self._adjacency

    def get_node(self, name: str) -> Optional[SyntaxNode]:
        return self._nodes.get(name)

    def get_outgoing_edges(self, node_name: str) -> List[SyntaxEdge]:
        return self._adjacency.get(node_name, [])

    def get_incoming_edges(self, node_name: str) -> List[SyntaxEdge]:
        return self._reverse_adjacency.get(node_name, [])

    def add_node(self, node: SyntaxNode) -> None:
        self._nodes[node.name] = node
        for concept in node.concepts:
            CONCEPT_TO_NODES[concept].append(node.name)

    def add_edge(self, edge: SyntaxEdge) -> None:
        self._edges.append(edge)
        self._adjacency[edge.from_node].append(edge)
        self._reverse_adjacency[edge.to_node].append(edge)

    def find_nodes_by_concept(self, concept: str) -> List[SyntaxNode]:
        node_names = CONCEPT_TO_NODES.get(concept, [])
        return [self._nodes[n] for n in node_names if n in self._nodes]

    def find_nodes_by_keyword(self, keyword: str) -> List[SyntaxNode]:
        kw_lower = keyword.lower()
        results = []
        for node in self._nodes.values():
            for k in node.keywords:
                if k.lower() in kw_lower or kw_lower in k.lower():
                    results.append(node)
                    break
        return results

    def query_composition(self, concept_list: List[str],
                          root_node: str = "function_def",
                          max_depth: int = 5) -> List[CompositionPath]:
        """
        查询如何组合概念生成代码。

        给定概念列表 (如 ["loop_for", "condition_if", "return"])，
        在语法图中找到从根节点出发能覆盖所有概念的最优路径。
        """
        remaining = set(concept_list)
        frontier: deque = deque()
        frontier.append(([root_node], 0.0, []))
        paths: List[CompositionPath] = []

        while frontier and len(paths) < 10:
            node_path, total_weight, edge_path = frontier.popleft()
            if len(node_path) > max_depth:
                continue

            current_nodes = set(node_path)
            for n in node_path:
                node = self._nodes.get(n)
                if node:
                    for c in node.concepts:
                        remaining.discard(c)

            if not remaining:
                paths.append(CompositionPath(
                    nodes=list(node_path),
                    edges=list(edge_path),
                    total_weight=total_weight,
                ))
                remaining = set(concept_list)
                continue

            last_node = node_path[-1]
            for edge in self._adjacency.get(last_node, []):
                if edge.to_node not in current_nodes or edge.to_node in [
                        "return_stmt", "call", "assign", "bool_compare",
                        "math_operation", "len_call", "range_call",
                        "slice_expr", "dict_literal", "set_literal"]:
                    frontier.append((
                        node_path + [edge.to_node],
                        total_weight + edge.weight,
                        edge_path + [edge],
                    ))

        paths.sort(key=lambda p: p.total_weight, reverse=True)
        return paths[:5]

    def path_to_concept_set(self, node_path: List[str]) -> Set[str]:
        concepts: Set[str] = set()
        for n in node_path:
            node = self._nodes.get(n)
            if node:
                concepts.update(node.concepts)
        return concepts

    def describe_node(self, node_name: str) -> Dict[str, Any]:
        node = self._nodes.get(node_name)
        if not node:
            return {"error": f"Unknown node: {node_name}"}
        outgoing = [e.to_node for e in self._adjacency.get(node_name, [])]
        incoming = [e.from_node for e in self._reverse_adjacency.get(node_name, [])]
        return {
            "name": node.name,
            "type": node.node_type,
            "concepts": node.concepts,
            "keywords": node.keywords,
            "is_leaf": node.is_leaf,
            "can_compose_with": outgoing,
            "can_be_composed_after": incoming,
            "template_preview": node.template[:60],
        }

    def describe_all_nodes(self) -> Dict[str, Dict[str, Any]]:
        return {name: self.describe_node(name) for name in self._nodes}

    def get_statistics(self) -> Dict[str, Any]:
        node_types = defaultdict(int)
        for node in self._nodes.values():
            node_types[node.node_type] += 1
        leaf_count = sum(1 for n in self._nodes.values() if n.is_leaf)
        concept_coverage = set()
        for node in self._nodes.values():
            concept_coverage.update(node.concepts)
        return {
            "total_nodes": len(self._nodes),
            "total_edges": len(self._edges),
            "node_types": dict(node_types),
            "leaf_nodes": leaf_count,
            "non_leaf_nodes": len(self._nodes) - leaf_count,
            "concepts_covered": len(concept_coverage),
            "concept_list": sorted(concept_coverage),
            "max_outgoing": max(
                (len(self._adjacency.get(n, [])) for n in self._nodes), default=0),
        }


__all__ = ["PythonSyntaxGraph"]
