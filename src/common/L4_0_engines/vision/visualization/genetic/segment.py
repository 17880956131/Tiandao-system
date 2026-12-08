# -*- coding: utf-8 -*-
"""
遗传可视化器 - 选段可视化

从 genetic_visualizer.py 拆分，处理基因序列选段的可视化
"""

import matplotlib.pyplot as plt
import networkx as nx
from typing import List, Dict, Any, Optional
from common.L3_0_base import BaseModule


class SegmentVisualizer(BaseModule):
    """基因序列选段可视化器"""

    def __init__(self, colors: Dict[str, str]):
        self.colors = colors

    def visualize_segment(self, gene_sequence: List[Dict[str, Any]],
                         start_layer: int,
                         end_layer: Optional[int] = None,
                         show_plot: bool = True,
                         save_path: Optional[str] = None) -> plt.Figure:
        """可视化基因序列的选段"""
        layers = {}
        connections = []

        for item in gene_sequence:
            if 'type' in item and 'id' in item:
                layers[item['id']] = item
            elif 'from_layer' in item and 'to_layer' in item:
                connections.append(item)

        G = nx.DiGraph()
        visited = set()
        queue = [start_layer]

        while queue:
            current = queue.pop(0)
            if current in visited:
                continue

            visited.add(current)

            if current in layers:
                layer = layers[current]
                layer_type = layer['type']
                params = layer['parameters']

                label = f"{layer_type}\n"
                if layer_type == 'input':
                    label += f"shape: {params['shape']}"
                elif layer_type == 'output':
                    label += f"units: {params['units']}"
                elif layer_type == 'conv2d':
                    label += f"filters: {params['filters']}\nkernel: {params['kernel_size']}"
                elif layer_type == 'dense':
                    label += f"units: {params['units']}"
                elif layer_type == 'maxpool2d':
                    label += f"pool: {params['pool_size']}"

                G.add_node(current, label=label, type=layer_type)

            for conn in connections:
                if conn['from_layer'] == current:
                    next_layer = conn['to_layer']
                    G.add_edge(current, next_layer)
                    queue.append(next_layer)

                    if end_layer is not None and next_layer == end_layer:
                        queue = []
                        break

        fig = plt.figure(figsize=(10, 6))
        pos = nx.spring_layout(G, seed=42, k=0.5)

        node_colors = []
        for node in G.nodes():
            node_type = G.nodes[node].get('type', 'unknown')
            node_colors.append(self.colors.get(node_type, '#CCCCCC'))
        nx.draw_networkx_nodes(G, pos, node_size=2500,
                               node_color=node_colors, alpha=0.8)

        nx.draw_networkx_edges(G, pos, arrowstyle='->',
                               arrowsize=20, edge_color='#999999')

        labels = nx.get_node_attributes(G, 'label')
        nx.draw_networkx_labels(
            G, pos, labels, font_size=9, font_weight='bold')

        if end_layer:
            plt.title(
                f'基因序列选段可视化 (层 {start_layer} 到 {end_layer})', fontsize=14)
        else:
            plt.title(f'基因序列选段可视化 (从层 {start_layer} 开始)', fontsize=14)

        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        if show_plot:
            plt.show()

        return fig
