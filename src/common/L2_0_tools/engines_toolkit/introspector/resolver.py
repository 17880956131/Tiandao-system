# -*- coding: utf-8 -*-
"""天道代码自省 — 符号引用解析器

将 AST 提取阶段产生的 UnresolvedRef 解析为确定的符号图边，
使用多策略管道: 精确名 → 限定名 → 导入 → 模糊匹配。
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

from typing import Dict, List, Optional, Tuple

from common.L1_0_definitions.types.code.introspector.types import (
    NodeKind, EdgeKind, Provenance, UnresolvedRef, ResolutionCandidate,
)
try:
    from common.L4_1_models.cognitive.engine.graph import GraphEngine
except ImportError:
    GraphEngine = None  # type: ignore


class SymbolResolver(ToolBase):
    """解析 UnresolvedRef → GraphEdge — CodeGraph ReferenceResolver

    多策略解析管道 (按置信度):
      1. isBuiltIn → 跳过
      2. exactNameInGraph → 直接匹配 (高置信度)
      3. qualifiedNameMatch → :: 限定名匹配
      4. importMatch → 通过 import_map 解析
      5. fuzzyMatch → 模糊匹配 (低置信度)
    """

    def __init__(self, graph: GraphEngine):
        self.graph = graph
        self._name_index: Dict[str, List[str]] = {}
        self._qualified_index: Dict[str, str] = {}
        self._build_index()

    def _build_index(self):
        """构建名称索引 — CodeGraph knownNames"""
        self._name_index.clear()
        self._qualified_index.clear()
        for nid, node in self.graph.nodes.items():
            if node.name:
                self._name_index.setdefault(node.name, []).append(nid)
            qn = node.attributes.get("qualified_name", "")
            if qn:
                self._qualified_index[qn] = nid

    def resolve(self, ref: UnresolvedRef,
                import_map: Dict[str, List[str]] = None) -> Optional[ResolutionCandidate]:
        """解析单个引用 — CodeGraph resolveOne 多策略管道"""
        name = ref.ref_name

        candidates = self._name_index.get(name, [])
        if candidates:
            best = self._find_best_match(candidates, ref)
            if best:
                return best

        for qn, nid in self._qualified_index.items():
            if qn.endswith(f"::{name}"):
                node = self.graph.nodes[nid]
                return ResolutionCandidate(
                    node_id=nid, name=node.name, kind=node.kind,
                    score=0.85, match_type="qualified"
                )

        if import_map and name in import_map:
            for full_name in import_map[name]:
                qn_match = self._qualified_index.get(full_name)
                if qn_match:
                    node = self.graph.nodes[qn_match]
                    return ResolutionCandidate(
                        node_id=qn_match, name=node.name, kind=node.kind,
                        score=0.70, match_type="import"
                    )

        if len(name) >= 3:
            for known_name, nids in self._name_index.items():
                if name.lower() in known_name.lower() or known_name.lower() in name.lower():
                    node = self.graph.nodes[nids[0]]
                    return ResolutionCandidate(
                        node_id=nids[0], name=node.name, kind=node.kind,
                        score=0.45, match_type="fuzzy"
                    )

        return None

    def _find_best_match(self, candidates: List[str],
                         ref: UnresolvedRef) -> Optional[ResolutionCandidate]:
        """CodeGraph findBestMatch 打分 — 同文件 + 同模块 + 类型匹配"""
        best = None
        best_score = -1

        for nid in candidates:
            node = self.graph.nodes.get(nid)
            if not node:
                continue
            score = 0.0

            if node.attributes.get("file") == ref.loc_file:
                score += 100

            if ref.ref_kind == EdgeKind.CALLS.value and node.kind in (
                    NodeKind.FUNCTION.value, NodeKind.METHOD.value):
                score += 25

            if ref.ref_kind == EdgeKind.EXTENDS.value and node.kind == NodeKind.CLASS.value:
                score += 25

            from_mod = self._extract_module(ref.from_node)
            node_mod = self._extract_module(nid)
            if from_mod and node_mod:
                from_parts = from_mod.split(".")
                node_parts = node_mod.split(".")
                shared = sum(1 for a, b in zip(from_parts, node_parts) if a == b)
                score += min(shared * 15, 80)

            if score > best_score:
                best_score = score
                best = ResolutionCandidate(
                    node_id=nid, name=node.name, kind=node.kind,
                    score=min(score / 100.0, 1.0),
                    match_type="exact" if score > 50 else "fuzzy"
                )

        return best

    def _extract_module(self, node_id: str) -> str:
        """从节点ID提取模块名"""
        for prefix in ["module::", "file::", "import::"]:
            if node_id.startswith(prefix):
                return node_id[len(prefix):]
        node = self.graph.nodes.get(node_id)
        if node:
            qn = node.attributes.get("qualified_name", "")
            parts = qn.split("::")
            if parts:
                return parts[0]
        return ""

    def resolve_all(self, refs: List[UnresolvedRef],
                    import_map: Dict[str, List[str]] = None) -> Tuple[int, int]:
        """批量解析 → 持久化边 — CodeGraph resolveAndPersistBatched"""
        resolved = 0
        for ref in refs:
            candidate = self.resolve(ref, import_map)
            if candidate and candidate.score > 0.3:
                self.graph.add_edge(
                    ref.from_node, candidate.node_id,
                    ref.ref_kind,
                    weight=candidate.score,
                    provenance=Provenance.AST.value,
                    confidence=candidate.score,
                    metadata={"match_type": candidate.match_type,
                              "ref_name": ref.ref_name}
                )
                resolved += 1

        return resolved, len(refs)
