# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""天道图引擎 — 参考 CodeGraph GraphTraverser + GraphQueryManager 设计

CodeGraph 核心设计模式:
  1. 双向邻接索引 (adj_out + adj_in) 使 BFS/DFS O(1) 邻居查找
  2. 优先边排序 (contains 优先→calls→其他) 使 BFS 遍历语义正确
  3. 批量邻居查询 (getNodesByIds) 消除 N+1 问题
  4. 多层防护: 深度限制 + 节点数限制 + 边类型过滤 + 去重访问集
  5. 影响半径分析: 逆向 BFS + 广度优先层级计数
  6. 最短路径: BFS 保证第一个找到的路径最短
  7. 循环依赖检测: DFS + 递归栈追踪
  8. 死代码检测: 无入边的未导出节点
  9. 图度量: 出/入度, Strahler数, 深度统计

本模块整合天道的 4 套独立图表示 (KnowledgeGraph/CausalGraph/ConceptEmbedding/MindMap)
为统一的可遍历有向属性图.
"""
from __future__ import annotations  # [P1052-批2] 注解惰性化，配合 numpy 懒加载

import torch
import torch.nn as nn
import logging
from collections import deque, defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
import heapq
# [P1052-批2] numpy 懒加载：移除顶层 import，下沉到 get_metrics/hits/pagerank

from common.L3_0_base.models_neural.module_builder import ModuleBuilder

from ._types import GraphNode, GraphEdge

# ═══════════════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════════════
from common.L3_0_base import BaseModule

logger = logging.getLogger("GraphEngine")


# ═══════════════════════════════════════════════════════
# 图引擎
# ═══════════════════════════════════════════════════════
class GraphEngine(nn.Module, BaseModule):
    """(P37 审计：项目共约100个Engine类。GraphEngine是统一图引擎，整合KnowledgeGraph+CausalGraph+ConceptEmbedding，提供图推理+图嵌入统一接口。)

    统一图引擎 — 整合 KnowledgeGraph + CausalGraph + ConceptEmbedding

    CodeGraph 参考:
      - GraphTraverser: BFS/DFS/调用者/被调用者/影响分析/最短路径
      - GraphQueryManager: 上下文查询/依赖分析/循环检测/死代码/度量
    """

    def __init__(self, name: str = "tiandao_graph", embedding_dim: int = 128, layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        self.name = name
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: Dict[Tuple[str, str, str], GraphEdge] = {}
        # 邻接索引 — CodeGraph 核心优化: O(1) 邻居查找
        self._adj_out: Dict[str, List[GraphEdge]] = defaultdict(list)
        self._adj_in: Dict[str, List[GraphEdge]] = defaultdict(list)
        # 版本号 (用于缓存失效)
        self._version = 0

        # 可学习参数 — 配置驱动构建
        self.embedding_dim = embedding_dim
        
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={'embedding_dim': embedding_dim}
        )

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — 当外部未提供配置时使用"""
        return [
            {
                'name': '_edge_weight_proj',
                'type': 'Linear',
                'args': {
                    'in_features': '${embedding_dim}',
                    'out_features': 1
                }
            },
            {
                'name': '_node_embedding_proj',
                'type': 'Linear',
                'args': {
                    'in_features': '${embedding_dim}',
                    'out_features': '${embedding_dim}'
                }
            }
        ]

    # ── CRUD ──
    def add_node(self, node_id: str, kind: str = None, name: str = "",
                 attributes: Dict = None, embedding: np.ndarray = None) -> GraphNode:
        if node_id in self.nodes:
            node = self.nodes[node_id]
            if kind is not None:
                node.kind = kind
            if name:
                node.name = name
            if attributes:
                node.attributes.update(attributes)
            if embedding is not None:
                node.embedding = embedding
        else:
            node = GraphNode(id=node_id, kind=kind or "concept", name=name or node_id,
                             attributes=attributes or {}, embedding=embedding)
            self.nodes[node_id] = node
        self._version += 1
        return node

    def add_edge(self, source: str, target: str, kind: str = "references",
                 weight: float = 1.0, provenance: str = "heuristic",
                 confidence: float = 0.5, metadata: Dict = None) -> GraphEdge:
        self.add_node(source)
        self.add_node(target)
        key = (source, target, kind)
        if key in self.edges:
            # 边已存在: 加权更新
            edge = self.edges[key]
            edge.weight = 0.7 * edge.weight + 0.3 * weight
            edge.confidence = min(1.0, edge.confidence + 0.05)
        else:
            edge = GraphEdge(source=source, target=target, kind=kind,
                             weight=weight, provenance=provenance,
                             confidence=confidence, metadata=metadata or {})
            self.edges[key] = edge
            self._adj_out[source].append(edge)
            self._adj_in[target].append(edge)
            self.nodes[source].outdegree += 1
            self.nodes[target].indegree += 1
        self._version += 1
        return edge

    def remove_node(self, node_id: str):
        if node_id not in self.nodes:
            return
        # 移除相关边
        for edge in list(self._adj_out.get(node_id, [])):
            self._adj_in[edge.target].remove(edge)
            del self.edges[(edge.source, edge.target, edge.kind)]
            self.nodes[edge.target].indegree -= 1
        for edge in list(self._adj_in.get(node_id, [])):
            self._adj_out[edge.source].remove(edge)
            del self.edges[(edge.source, edge.target, edge.kind)]
            self.nodes[edge.source].outdegree -= 1
        self._adj_out.pop(node_id, None)
        self._adj_in.pop(node_id, None)
        del self.nodes[node_id]
        self._version += 1

    def has_node(self, node_id: str) -> bool:
        return node_id in self.nodes

    def get_edges(self, source: str = None, target: str = None, kind: str = None) -> List[GraphEdge]:
        result = []
        for edge in self.edges.values():
            if source and edge.source != source: continue
            if target and edge.target != target: continue
            if kind and edge.kind != kind: continue
            result.append(edge)
        return result

    def get_neighbors(self, node_id: str, direction: str = "out") -> List[str]:
        if direction == "out":
            return list(set(e.target for e in self._adj_out.get(node_id, [])))
        elif direction == "in":
            return list(set(e.source for e in self._adj_in.get(node_id, [])))
        else:  # both
            out = set(e.target for e in self._adj_out.get(node_id, []))
            inc = set(e.source for e in self._adj_in.get(node_id, []))
            return list(out | inc)

    # ── BFS 遍历 (CodeGraph traverseBFS) ──
    def bfs(self, start: str, max_depth: int = 5, max_nodes: int = 200,
            edge_kinds: List[str] = None, node_kinds: List[str] = None,
            direction: str = "out") -> List[Tuple[str, int, str]]:
        """广度优先搜索 → 返回 [(node_id, depth, via_edge_kind), ...]

        CodeGraph 参考: 优先边排序 (contains > calls > others)
        """
        if start not in self.nodes:
            return []
        visited = {start}
        result = [(start, 0, "root")]
        queue = deque([(start, 0)])

        while queue and len(result) < max_nodes:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue

            if direction == "out":
                neighbors = self._adj_out.get(current, [])
            elif direction == "in":
                neighbors = self._adj_in.get(current, [])
            else:
                neighbors = self._adj_out.get(current, []) + self._adj_in.get(current, [])

            # 边优先级排序 (CodeGraph: contains 先于 calls 先于 其他)
            priority = {"contains": 0, "calls": 1, "extends": 1, "implements": 1,
                        "causes": 2, "part_of": 2, "references": 3, "similar_to": 3}
            neighbors.sort(key=lambda e: priority.get(e.kind, 3))

            for edge in neighbors:
                nid = edge.target if direction != "in" else edge.source
                if edge_kinds and edge.kind not in edge_kinds:
                    continue
                if node_kinds and nid in self.nodes and self.nodes[nid].kind not in node_kinds:
                    continue
                if nid not in visited:
                    visited.add(nid)
                    result.append((nid, depth + 1, edge.kind))
                    queue.append((nid, depth + 1))
                    if len(result) >= max_nodes:
                        break

        return result

    # ── DFS (CodeGraph traverseDFS) ──
    def dfs(self, start: str, max_depth: int = 10, max_nodes: int = 100,
            edge_kinds: List[str] = None) -> List[Tuple[str, int, str]]:
        if start not in self.nodes:
            return []
        visited = set()
        result = []
        stack = [(start, 0, "root")]

        while stack:
            current, depth, via = stack.pop()
            if current in visited or depth > max_depth:
                continue
            visited.add(current)
            result.append((current, depth, via))
            if len(result) >= max_nodes:
                break
            for edge in reversed(self._adj_out.get(current, [])):
                if edge_kinds and edge.kind not in edge_kinds:
                    continue
                if edge.target not in visited:
                    stack.append((edge.target, depth + 1, edge.kind))
        return result

    # ── 最短路径 (CodeGraph findPath BFS) ──
    def shortest_path(self, source: str, target: str,
                      max_depth: int = 10) -> Optional[List[Tuple[str, str]]]:
        """BFS 最短路径 → 返回 [(node, via_edge_kind), ...]"""
        if source not in self.nodes or target not in self.nodes:
            return None
        if source == target:
            return [(source, "self")]

        visited = {source}
        parent: Dict[str, Tuple[str, str]] = {}
        queue = deque([source])

        while queue:
            current = queue.popleft()
            for edge in self._adj_out.get(current, []):
                if edge.target not in visited:
                    visited.add(edge.target)
                    parent[edge.target] = (current, edge.kind)
                    queue.append(edge.target)
                    if edge.target == target:
                        # 重建路径
                        path = [(target, edge.kind)]
                        node = current
                        while node in parent:
                            p, k = parent[node]
                            path.append((node, k))
                            node = p
                        path.append((source, "start"))
                        return list(reversed(path))
        return None

    # ── 影响半径 (CodeGraph getImpactRadius 逆向BFS) ──
    def impact_analysis(self, node_id: str, max_depth: int = 4) -> Dict[str, Any]:
        """变更影响分析 — 逆向BFS计算受影响的节点数/层级"""
        if node_id not in self.nodes:
            return {"error": "node not found"}

        visited = {node_id}
        level_counts = {}
        queue = deque([(node_id, 0)])
        affected_nodes = []

        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in self._adj_in.get(current, []):
                if edge.source not in visited:
                    visited.add(edge.source)
                    lvl = depth + 1
                    level_counts[lvl] = level_counts.get(lvl, 0) + 1
                    affected_nodes.append({
                        "node": edge.source,
                        "name": self.nodes[edge.source].name,
                        "kind": edge.kind,
                        "depth": lvl
                    })
                    queue.append((edge.source, lvl))

        return {
            "root": node_id,
            "root_name": self.nodes[node_id].name,
            "total_affected": len(affected_nodes),
            "max_depth_reached": max(level_counts.keys()) if level_counts else 0,
            "level_counts": level_counts,
            "affected": affected_nodes[:50]
        }

    # ── 循环依赖检测 (CodeGraph findCircularDependencies DFS+栈) ──
    def detect_cycles(self, max_cycle_len: int = 10) -> List[List[str]]:
        """DFS + 递归栈检测有向图中的环"""
        cycles = []
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {nid: WHITE for nid in self.nodes}
        parent: Dict[str, Optional[str]] = {}

        def dfs_visit(u: str):
            color[u] = GRAY
            for edge in self._adj_out.get(u, []):
                v = edge.target
                if v not in color:
                    continue
                if color[v] == GRAY:
                    # 找到一个环
                    cycle = [v]
                    p = u
                    while p != v and p is not None:
                        cycle.append(p)
                        p = parent.get(p)
                        if len(cycle) > max_cycle_len:
                            break
                    cycle.append(v)
                    if len(cycle) <= max_cycle_len + 1:
                        cycles.append(list(reversed(cycle)))
                elif color[v] == WHITE:
                    parent[v] = u
                    dfs_visit(v)
            color[u] = BLACK

        for node_id in list(self.nodes.keys()):
            if color[node_id] == WHITE:
                dfs_visit(node_id)

        return cycles[:20]

    # ── 死代码检测 (CodeGraph findDeadCode) ──
    def detect_dead_nodes(self) -> List[Dict[str, Any]]:
        """检测无引用(被孤立)的节点"""
        dead = []
        for nid, node in self.nodes.items():
            if node.indegree == 0 and node.outdegree == 0:
                dead.append({"id": nid, "name": node.name, "kind": node.kind, "reason": "完全孤立"})
            elif node.indegree == 0 and node.attributes.get("is_entry") != True:
                dead.append({"id": nid, "name": node.name, "kind": node.kind, "reason": "无入边(无引用者)"})
        return dead

    # ── 图度量 ──
    def get_metrics(self) -> Dict[str, Any]:
        import numpy as np  # [P1052-批2] 懒加载
        degs_in = [n.indegree for n in self.nodes.values()]
        degs_out = [n.outdegree for n in self.nodes.values()]
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "avg_indegree": round(np.mean(degs_in), 2) if degs_in else 0,
            "avg_outdegree": round(np.mean(degs_out), 2) if degs_out else 0,
            "max_indegree": max(degs_in) if degs_in else 0,
            "max_outdegree": max(degs_out) if degs_out else 0,
            "kind_distribution": {
                k: len([n for n in self.nodes.values() if n.kind == k])
                for k in set(n.kind for n in self.nodes.values())
            },
            "edge_kind_distribution": {
                k: len([e for e in self.edges.values() if e.kind == k])
                for k in set(e.kind for e in self.edges.values())
            },
            "version": self._version,
        }

    # ── HITS 算法 (节点权威性排名) ──
    def hits(self, iterations: int = 20, tolerance: float = 1e-6) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Hub-Authority 算法 — 计算 hub 和 authority 分数"""
        n = len(self.nodes)
        if n == 0:
            return {}, {}

        import numpy as np  # [P1052-批2] 懒加载
        node_ids = list(self.nodes.keys())
        idx = {nid: i for i, nid in enumerate(node_ids)}
        hub = np.ones(n) / n
        auth = np.ones(n) / n

        # 构建邻接矩阵
        A = np.zeros((n, n))
        for (s, t, k), edge in self.edges.items():
            if s in idx and t in idx:
                A[idx[s], idx[t]] = edge.weight

        for _ in range(iterations):
            prev_auth = auth.copy()
            auth = A.T @ hub
            auth = auth / (auth.sum() + 1e-10)
            hub = A @ auth
            hub = hub / (hub.sum() + 1e-10)
            if np.max(np.abs(auth - prev_auth)) < tolerance:
                break

        return (
            {node_ids[i]: float(auth[i]) for i in range(n)},
            {node_ids[i]: float(hub[i]) for i in range(n)}
        )

    # ── PageRank ──
    def pagerank(self, damping: float = 0.85, iterations: int = 30) -> Dict[str, float]:
        n = len(self.nodes)
        if n == 0:
            return {}
        import numpy as np  # [P1052-批2] 懒加载
        node_ids = list(self.nodes.keys())
        idx = {nid: i for i, nid in enumerate(node_ids)}
        pr = np.ones(n) / n

        for _ in range(iterations):
            new_pr = np.ones(n) * (1 - damping) / n
            for (s, t, _), edge in self.edges.items():
                if s in idx and t in idx:
                    outdeg = self.nodes[s].outdegree
                    if outdeg > 0:
                        new_pr[idx[t]] += damping * pr[idx[s]] / outdeg
            pr = new_pr / new_pr.sum()

        return {node_ids[i]: float(pr[i]) for i in range(n)}

    # ── 连通分量 ──
    def connected_components(self) -> List[Set[str]]:
        visited = set()
        components = []
        for nid in self.nodes:
            if nid not in visited:
                comp = set()
                queue = deque([nid])
                while queue:
                    u = queue.popleft()
                    if u in comp:
                        continue
                    comp.add(u)
                    visited.add(u)
                    for e in self._adj_out.get(u, []) + self._adj_in.get(u, []):
                        neighbor = e.target if e.source == u else e.source
                        if neighbor not in comp:
                            queue.append(neighbor)
                components.append(comp)
        return components

    # ── 子图快照 ──
    def subgraph(self, root: str, max_depth: int = 3) -> 'GraphEngine':
        """从root出发获取子图"""
        sg = GraphEngine(name=f"subgraph_of_{root}")
        visited = self.bfs(root, max_depth=max_depth)
        for node_id, depth, via in visited:
            orig = self.nodes[node_id]
            sg.add_node(node_id, kind=orig.kind, name=orig.name,
                        attributes=orig.attributes, embedding=orig.embedding)
        for (s, t, k), edge in self.edges.items():
            if s in sg.nodes and t in sg.nodes:
                sg.add_edge(s, t, k, edge.weight, edge.provenance, edge.confidence, edge.metadata)
        return sg

    def forward(self, node_features: torch.Tensor, edge_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向传播：输入节点特征，输出图结构编码"""
        if hasattr(self, '_node_embedding_proj'):
            return self._node_embedding_proj(node_features)
        return node_features

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，已收口为无 randn/无 backward 的废弃 shim；训练请走 graph_reconstruction 统一接口", DeprecationWarning, stacklevel=2)
        """[P1052-批2] 废弃 shim：确定性前向，禁止 randn/backward。

        真实训练闭环见 graph_reconstruction.GraphReconstructionTrainable。
        """
        self.eval()  # 废弃 shim 不更新参数
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        hidden_dim = self.embedding_dim

        # 确定性节点特征：由真实 sensory 确定性派生（无 randn）
        node_feats = torch.zeros(B, hidden_dim, device=device)
        if sensory.shape[-1] >= hidden_dim:
            node_feats = sensory[:, :hidden_dim] * 0.3
        elif sensory.shape[-1] > 0:
            node_feats[:, :sensory.shape[-1]] = sensory * 0.3

        with torch.no_grad():
            projected = self.forward(node_feats)
            # 确定性目标：投影自身的稳态目标（无 randn），仅记录不反传
            target = projected.detach() * 0.0
            loss = torch.nn.functional.mse_loss(projected, target) * 0.01

        return {
            "graph_loss": float(loss.item()),
            "projected_norm": float(torch.norm(projected).item()),
            "pipeline": "graph_engine",
        }

    def __repr__(self) -> str:
        return (f"GraphEngine({self.name}, "
                f"nodes={len(self.nodes)}, edges={len(self.edges)}, "
                f"version={self._version})")


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_graph = GraphEngine(name="tiandao_main")

def get_default_graph() -> GraphEngine:
    return _default_graph


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    g = GraphEngine("test_graph")
    g.add_node("apple", "object", "苹果", {"color": "red", "taste": "sweet"})
    g.add_node("banana", "object", "香蕉", {"color": "yellow"})
    g.add_node("fruit", "concept", "水果")
    g.add_edge("apple", "fruit", "part_of", weight=0.9)
    g.add_edge("banana", "fruit", "part_of", weight=0.9)
    g.add_node("eat", "action", "吃")
    g.add_edge("eat", "apple", "references", weight=0.7)
    g.add_edge("eat", "banana", "references", weight=0.7)

    print(f"Graph:  {g}")
    bfs = g.bfs("eat")
    print(f"BFS:    {[(n, d) for n, d, _ in bfs]}")
    path = g.shortest_path("eat", "banana")
    print(f"Path:   {path}")
    impact = g.impact_analysis("fruit")
    print(f"Impact: total={impact['total_affected']}")
    dead = g.detect_dead_nodes()
    print(f"Dead:   {dead}")
    metrics = g.get_metrics()
    print(f"Metrics: nodes={metrics['node_count']}, edges={metrics['edge_count']}")
    auth, hub = g.hits(iterations=10)
    print(f"HITS:   auth={dict((k, round(v,2)) for k,v in sorted(auth.items()))}")

    sub = g.subgraph("fruit", max_depth=1)
    print(f"Subgraph: {sub}")

    cc = g.connected_components()
    print(f"Components: {len(cc)} component(s), sizes={[len(c) for c in cc]}")
