# -*- coding: utf-8 -*-
"""
Graph Builder - 基因序列 → networkx 计算图构建
"""
import networkx as nx
from typing import Any, Dict, List, Tuple


def parse_sequence(gene_sequence: List[Dict[str, Any]]
                   ) -> Tuple[List[Dict], List[Dict]]:
    """解析基因序列，分离层节点和连接边"""
    layers = []
    connections = []
    for item in gene_sequence:
        if 'type' in item and 'id' in item:
            layers.append(item)
        elif 'from_layer' in item and 'to_layer' in item:
            connections.append(item)
    return layers, connections


def build_graph(gene_sequence: List[Dict[str, Any]],
                style: str = 'standard') -> nx.DiGraph:
    """从基因序列构建 networkx 有向图"""
    G = nx.DiGraph()
    layers, connections = parse_sequence(gene_sequence)
    try:
        from common.L4_0_engines.vision.visualization.base import make_node_label
    except ImportError:
        return G
    for layer in layers:
        lid = layer['id']
        ltype = layer['type']
        params = layer.get('parameters', {})
        label = make_node_label(ltype, params, style)
        G.add_node(lid, label=label, type=ltype, params=params)
    for conn in connections:
        G.add_edge(conn['from_layer'], conn['to_layer'])
    return G


def build_subgraph(gene_sequence: List[Dict[str, Any]],
                   start_layer: int,
                   end_layer: int = None,
                   style: str = 'standard') -> nx.DiGraph:
    """构建以 start_layer 为起点的子图（BFS 遍历）"""
    layers_dict = {}
    connections = []
    for item in gene_sequence:
        if 'type' in item and 'id' in item:
            layers_dict[item['id']] = item
        elif 'from_layer' in item and 'to_layer' in item:
            connections.append(item)

    G = nx.DiGraph()
    visited = set()
    queue = [start_layer]
    try:
        from common.L4_0_engines.vision.visualization.base import make_node_label
    except ImportError:
        return G
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        if cur in layers_dict:
            layer = layers_dict[cur]
            ltype = layer['type']
            params = layer.get('parameters', {})
            label = make_node_label(ltype, params, style)
            G.add_node(cur, label=label, type=ltype, params=params)
        for conn in connections:
            if conn['from_layer'] == cur:
                nxt = conn['to_layer']
                G.add_edge(cur, nxt)
                queue.append(nxt)
                if end_layer is not None and nxt == end_layer:
                    queue.clear()
                    break
    return G


def color_nodes(G: nx.DiGraph,
                highlight_ids: List[int] = None) -> List[str]:
    """按节点类型或高亮状态返回颜色列表"""
    colors = []
    hl = set(highlight_ids or [])
    for node in G.nodes():
        if node in hl:
            colors.append('#FF6B6B')
        else:
            ntype = G.nodes[node].get('type', 'unknown')
            from common.L4_0_engines.vision.visualization.base import NODE_COLORS
            colors.append(NODE_COLORS.get(ntype, '#CCCCCC'))
    return colors
