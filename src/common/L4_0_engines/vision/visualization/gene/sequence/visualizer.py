# -*- coding: utf-8 -*-
"""
基因序列可视化器 - 处理基因序列和选段的可视化
"""

import matplotlib.pyplot as plt
import networkx as nx
import logging
from typing import List, Dict, Any, Optional
from common.L3_0_base import BaseModule


class GeneSequenceVisualizerL413(BaseModule):
    """基因序列可视化器"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.colors = {
            'input': '#4CAF50',
            'output': '#2196F3',
            'conv2d': '#FF9800',
            'dense': '#9C27B0',
            'flatten': '#607D8B',
            'maxpool2d': '#795548',
            'relu': '#FF5722',
            'softmax': '#E91E63'
        }

    def _parse_gene_sequence(self, gene_sequence: List[Dict[str, Any]]) -> tuple:
        """解析基因序列为层和连接"""
        layers = []
        connections = []

        for item in gene_sequence:
            if 'type' in item and 'id' in item:
                layers.append(item)
            elif 'from_layer' in item and 'to_layer' in item:
                connections.append(item)

        return layers, connections

    def _create_node_label(self, layer_type: str, params: Dict[str, Any]) -> str:
        """创建节点标签"""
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
        return label

    def _build_graph(self, layers: List[Dict[str, Any]], connections: List[Dict[str, Any]]) -> nx.DiGraph:
        """构建计算图"""
        G = nx.DiGraph()

        for layer in layers:
            layer_id = layer['id']
            layer_type = layer['type']
            params = layer['parameters']
            label = self._create_node_label(layer_type, params)
            G.add_node(layer_id, label=label, type=layer_type)

        for conn in connections:
            G.add_edge(conn['from_layer'], conn['to_layer'])

        return G

    def _draw_graph(self, G: nx.DiGraph, title: str, node_size: int = 3000, font_size: int = 10):
        """绘制计算图"""
        pos = nx.spring_layout(G, seed=42, k=0.5)

        node_colors = [self.colors.get(
            G.nodes[node]['type'], '#CCCCCC') for node in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_size=node_size,
                               node_color=node_colors, alpha=0.8)
        nx.draw_networkx_edges(G, pos, arrowstyle='->',
                               arrowsize=20, edge_color='#999999')

        labels = nx.get_node_attributes(G, 'label')
        nx.draw_networkx_labels(
            G, pos, labels, font_size=font_size, font_weight='bold')

        plt.title(title, fontsize=16)
        plt.axis('off')

    def visualize_sequence(self, gene_sequence: List[Dict[str, Any]],
                           show_plot: bool = True,
                           save_path: Optional[str] = None) -> plt.Figure:
        """可视化基因序列"""
        layers, connections = self._parse_gene_sequence(gene_sequence)

        fig = plt.figure(figsize=(12, 8))
        G = self._build_graph(layers, connections)
        self._draw_graph(G, '基因序列可视化 - 模型架构')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info("基因序列可视化已保存到: %s", save_path)

        if show_plot:
            plt.show()

        return fig

    def visualize_segment(self, gene_sequence: List[Dict[str, Any]],
                          start_layer: int,
                          end_layer: Optional[int] = None,
                          show_plot: bool = True,
                          save_path: Optional[str] = None) -> plt.Figure:
        """可视化基因序列的选段"""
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

        while queue:
            current = queue.pop(0)
            if current in visited:
                continue

            visited.add(current)

            if current in layers_dict:
                layer = layers_dict[current]
                layer_type = layer['type']
                params = layer['parameters']
                label = self._create_node_label(layer_type, params)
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

        title = f'基因序列选段可视化 (层 {start_layer} 到 {end_layer})' if end_layer else f'基因序列选段可视化 (从层 {start_layer} 开始)'
        self._draw_graph(G, title, node_size=2500, font_size=9)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info("基因序列选段可视化已保存到: %s", save_path)

        if show_plot:
            plt.show()

        return fig
