# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""遗传编码可视化 - 子模块5


基因序列可视化、选段渲染、目标矩阵可视化。
"""

import matplotlib.pyplot as plt
import networkx as nx
import logging
from typing import List, Dict, Any, Optional



COLORS = {
    'input': '#4CAF50', 'output': '#2196F3', 'conv2d': '#FF9800',
    'dense': '#9C27B0', 'flatten': '#607D8B', 'maxpool2d': '#795548',
    'relu': '#FF5722', 'softmax': '#E91E63'
}


class GeneSequenceVisualizerGenetic(BaseModule):
    """基因序列可视化器"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def visualize(self, gene_sequence: List[Dict[str, Any]],
                  show_plot=True, save_path=None) -> Optional[plt.Figure]:
        layers, connections = self._parse(gene_sequence)
        if not layers:
            return None
        G = self._build_graph(layers, connections)
        fig, ax = plt.subplots(figsize=(14, 8))
        pos = nx.spring_layout(G, seed=42)
        node_colors = [COLORS.get(G.nodes[n].get('type', 'default'), '#CCC')
                       for n in G.nodes()]
        labels = {n: self._label(G.nodes[n]) for n in G.nodes()}
        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                               node_size=2000, alpha=0.9, ax=ax)
        nx.draw_networkx_edges(G, pos, edge_color='gray',
                               arrows=True, arrowsize=20, ax=ax)
        nx.draw_networkx_labels(G, pos, labels, font_size=8,
                                font_weight='bold', ax=ax)
        ax.set_title("基因序列可视化", fontsize=14, fontweight='bold')
        ax.axis('off')
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        if show_plot:
            plt.show()
        return fig

    def _parse(self, seq):
        layers, connections = [], []
        for item in seq:
            if 'type' in item and 'id' in item:
                layers.append(item)
            elif 'from_layer' in item and 'to_layer' in item:
                connections.append(item)
        return layers, connections

    def _build_graph(self, layers, connections):
        G = nx.DiGraph()
        for l in layers:
            G.add_node(l['id'], type=l['type'],
                       params=l.get('parameters', {}))
        for c in connections:
            G.add_edge(c['from_layer'], c['to_layer'])
        return G

    def _label(self, node_data):
        t, p = node_data['type'], node_data.get('params', {})
        if t == 'input':
            return f"input\n{p.get('shape', '?')}"
        if t == 'output':
            return f"output\n{p.get('units', '?')}"
        if t == 'conv2d':
            return f"conv2d\n{p.get('filters', '?')}"
        if t == 'dense':
            return f"dense\n{p.get('units', '?')}"
        return t

    def visualize_segment(self, seq, start_idx, end_idx=None,
                          show_plot=True, save_path=None):
        total = len(seq)
        e = end_idx if end_idx else total
        title = f"基因序列选段 [{start_idx}:{end_idx or 'end'}]"
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.barh(0, total, color='lightgray', height=0.5)
        ax.barh(0, e - start_idx, left=start_idx, color='#FF5722', height=0.5)
        ax.set_xlim(0, total)
        ax.set_yticks([])
        ax.set_title(title, fontsize=12, fontweight='bold')
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=100, bbox_inches='tight')
        if show_plot:
            plt.show()
        return fig


class TargetMatrixVisualizer(BaseModule):
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def visualize(self, target_matrix, labels=None, title="目标矩阵",
                  show_plot=True, save_path=None):
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(target_matrix, cmap='viridis', aspect='auto')
        plt.colorbar(im, ax=ax)
        if labels:
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        if show_plot:
            plt.show()
        return fig

    def visualize_comparison(self, matrices, labels=None,
                             show_plot=True, save_path=None):
        n = len(matrices)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        if n == 1:
            axes = [axes]
        for ax, (name, matrix) in zip(axes, matrices.items()):
            im = ax.imshow(matrix, cmap='viridis', aspect='auto')
            plt.colorbar(im, ax=ax)
            if labels:
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=45, fontsize=6)
            ax.set_title(name, fontsize=10)
        plt.suptitle("目标矩阵比较", fontsize=14, fontweight='bold')
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        if show_plot:
            plt.show()
        return fig


class GeneticBlueprintGenerator(BaseModule):
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def generate_random_blueprint(self, num_layers=5):
        import random
        types = ['input', 'conv2d', 'maxpool2d', 'dense', 'output']
        pmap = {
            'input': {'shape': (28, 28, 1)},
            'conv2d': {'filters': random.randint(16, 128),
                       'kernel_size': random.choice([3, 5])},
            'maxpool2d': {'pool_size': 2},
            'dense': {'units': random.choice([64, 128, 256])},
            'output': {'units': 10}
        }
        seq = []
        for i in range(num_layers):
            t = types[min(i, len(types) - 1)]
            seq.append({'id': i, 'type': t, 'parameters': pmap.get(t, {})})
        for i in range(num_layers - 1):
            seq.append({'from_layer': i, 'to_layer': i + 1})
        return seq

    def generate_from_template(self, name='cnn_classifier'):
        templates = {
            'cnn_classifier': [
                {'id': 0, 'type': 'input', 'parameters': {'shape': (32, 32, 3)}},
                {'id': 1, 'type': 'conv2d', 'parameters': {'filters': 32, 'kernel_size': 3}},
                {'id': 2, 'type': 'relu', 'parameters': {}},
                {'id': 3, 'type': 'maxpool2d', 'parameters': {'pool_size': 2}},
                {'id': 4, 'type': 'conv2d', 'parameters': {'filters': 64, 'kernel_size': 3}},
                {'id': 5, 'type': 'relu', 'parameters': {}},
                {'id': 6, 'type': 'flatten', 'parameters': {}},
                {'id': 7, 'type': 'dense', 'parameters': {'units': 128}},
                {'id': 8, 'type': 'output', 'parameters': {'units': 10}},
                {'from_layer': 0, 'to_layer': 1}, {'from_layer': 1, 'to_layer': 2},
                {'from_layer': 2, 'to_layer': 3}, {'from_layer': 3, 'to_layer': 4},
                {'from_layer': 4, 'to_layer': 5}, {'from_layer': 5, 'to_layer': 6},
                {'from_layer': 6, 'to_layer': 7}, {'from_layer': 7, 'to_layer': 8},
            ]
        }
        return templates.get(name, self.generate_random_blueprint())


# [2026-07-31 P0-fix] 历史别名
# 类名从 GeneSequenceVisualizer 演化为 GeneSequenceVisualizerGenetic, 添加别名保持向后兼容
# visual/__init__.py 通过 getattr(_mod, 'GeneSequenceVisualizer') 加载
GeneSequenceVisualizer = GeneSequenceVisualizerGenetic


__all__ = ['GeneSequenceVisualizer', 'GeneSequenceVisualizerGenetic',
           'TargetMatrixVisualizer', 'GeneticBlueprintGenerator']
