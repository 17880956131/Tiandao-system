# -*- coding: utf-8 -*-
"""
遗传可视化器 - 基因序列可视化

从 genetic_visualizer.py 拆分，处理基因序列的完整可视化
"""

import matplotlib.pyplot as plt
import networkx as nx
from typing import List, Dict, Any, Optional
from common.L3_0_base import BaseModule


class SequenceVisualizer(BaseModule):
    """基因序列可视化器"""

    def __init__(self, colors: Dict[str, str]):
        self.colors = colors

    def visualize_gene_sequence(self, gene_sequence: List[Dict[str, Any]],
                                show_plot: bool = True,
                                save_path: Optional[str] = None) -> plt.Figure:
        """可视化基因序列"""
        layers = []
        connections = []

        for item in gene_sequence:
            if 'type' in item and 'id' in item:
                layers.append(item)
            elif 'from_layer' in item and 'to_layer' in item:
                connections.append(item)

        fig = plt.figure(figsize=(12, 8))
        G = nx.DiGraph()

        for layer in layers:
            layer_id = layer['id']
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

            G.add_node(layer_id, label=label, type=layer_type)

        for conn in connections:
            G.add_edge(conn['from_layer'], conn['to_layer'])

        pos = nx.spring_layout(G, seed=42, k=0.5)

        node_colors = [self.colors.get(
            G.nodes[node]['type'], '#CCCCCC') for node in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_size=3000,
                               node_color=node_colors, alpha=0.8)

        nx.draw_networkx_edges(G, pos, arrowstyle='->',
                               arrowsize=20, edge_color='#999999')

        labels = nx.get_node_attributes(G, 'label')
        nx.draw_networkx_labels(
            G, pos, labels, font_size=10, font_weight='bold')

        plt.title('基因序列可视化 - 模型架构', fontsize=16)
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        if show_plot:
            plt.show()

        return fig
