# -*- coding: utf-8 -*-
"""

LISP可视化器 - 处理LISP风格架构编码的可视化
"""
from common.L3_0_base import BaseModule

import matplotlib.pyplot as plt
import networkx as nx
import logging
from typing import List, Dict, Any, Optional
_logger = logging.getLogger(__name__)


class LISPVidualizer(BaseModule):
    """LISP可视化器"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.lisp_parser = None

        try:
            from .parser import LISPParser
            self.lisp_parser = LISPParser()
        except ImportError as e:
            _logger.debug("__init__ 执行失败: %s", e)
            self.logger.warning("LISP解析器导入失败")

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

    def visualize(self, lisp_code: str,
                  show_plot: bool = True,
                  save_path: Optional[str] = None) -> plt.Figure:
        """可视化LISP风格的架构编码"""
        if not self.lisp_parser:
            self.logger.error("LISP解析器未初始化")
            return None

        try:
            ast = self.lisp_parser.parse(lisp_code)
            gene_sequence = self.lisp_parser.ast_to_gene_sequence(ast)
            return self._visualize_gene_sequence(gene_sequence, 'LISP架构可视化', show_plot, save_path)
        except Exception as e:
            self.logger.error("LISP代码可视化失败: %s", e)
            return None

    def visualize_segment(self, lisp_code: str,
                          start_idx: int,
                          end_idx: Optional[int] = None,
                          show_plot: bool = True,
                          save_path: Optional[str] = None) -> plt.Figure:
        """可视化LISP编码的选段"""
        if not self.lisp_parser:
            self.logger.error("LISP解析器未初始化")
            return None

        try:
            ast = self.lisp_parser.parse(lisp_code)
            layer_names = self.lisp_parser.get_layer_names(ast)

            if end_idx is None:
                end_idx = len(layer_names)

            sub_ast = self.lisp_parser.slice_architecture(
                ast, start_idx, end_idx)
            gene_sequence = self.lisp_parser.ast_to_gene_sequence(
                [['Sequential'] + sub_ast])

            title = f'LISP选段可视化 (层 {start_idx} 到 {end_idx})'
            return self._visualize_gene_sequence(gene_sequence, title, show_plot, save_path)
        except Exception as e:
            self.logger.error("LISP选段可视化失败: %s", e)
            return None

    def highlight(self, lisp_code: str,
                  highlight_indices: List[int],
                  show_plot: bool = True,
                  save_path: Optional[str] = None) -> plt.Figure:
        """高亮显示LISP编码的选段"""
        if not self.lisp_parser:
            self.logger.error("LISP解析器未初始化")
            return None

        try:
            ast = self.lisp_parser.parse(lisp_code)
            gene_sequence = self.lisp_parser.ast_to_gene_sequence(ast)

            fig = plt.figure(figsize=(12, 8))
            G = self._build_graph(gene_sequence)

            for node in G.nodes():
                layer_id = node
                layer_type = G.nodes[node]['type']
                params = G.nodes[node]['params']

                label = f"{layer_type}\n"
                if layer_type == 'conv2d':
                    label += f"in: {params.get('in_channels', 'N/A')}\nout: {params.get('out_channels', 'N/A')}"
                elif layer_type == 'dense':
                    label += f"in: {params.get('in_features', 'N/A')}\nout: {params.get('out_features', 'N/A')}"
                elif layer_type == 'maxpool2d':
                    label += f"kernel: {params.get('kernel_size', 'N/A')}"

                G.nodes[node]['label'] = label
                G.nodes[node]['highlighted'] = (
                    layer_id - 1) in highlight_indices

            pos = nx.spring_layout(G, seed=42, k=0.5)

            node_colors = []
            for node in G.nodes():
                if G.nodes[node].get('highlighted', False):
                    node_colors.append('#FF6B6B')
                else:
                    node_type = G.nodes[node].get('type', 'unknown')
                    node_colors.append(self.colors.get(node_type, '#CCCCCC'))

            nx.draw_networkx_nodes(
                G, pos, node_size=3000, node_color=node_colors, alpha=0.8)
            nx.draw_networkx_edges(
                G, pos, arrowstyle='->', arrowsize=20, edge_color='#999999')

            labels = nx.get_node_attributes(G, 'label')
            nx.draw_networkx_labels(
                G, pos, labels, font_size=10, font_weight='bold')

            plt.title('LISP架构选段高亮', fontsize=16)
            plt.axis('off')

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info("LISP架构选段高亮已保存到: %s", save_path)

            if show_plot:
                plt.show()

            return fig
        except Exception as e:
            self.logger.error("LISP选段高亮失败: %s", e)
            return None

    def get_layer_names(self, lisp_code: str) -> List[str]:
        """获取LISP编码中的层名称列表"""
        if not self.lisp_parser:
            self.logger.error("LISP解析器未初始化")
            return []

        try:
            ast = self.lisp_parser.parse(lisp_code)
            return self.lisp_parser.get_layer_names(ast)
        except Exception as e:
            self.logger.error("获取层名称失败: %s", e)
            return []

    def render(self, lisp_code: str,
               style: str = 'standard',
               show_plot: bool = True,
               save_path: Optional[str] = None) -> plt.Figure:
        """使用graphviz风格绘制LISP架构"""
        if not self.lisp_parser:
            self.logger.error("LISP解析器未初始化")
            return None

        try:
            ast = self.lisp_parser.parse(lisp_code)
            gene_sequence = self.lisp_parser.ast_to_gene_sequence(ast)
            return self._render_gene_sequence(gene_sequence, style, show_plot, save_path)
        except Exception as e:
            self.logger.error("LISP架构渲染失败: %s", e)
            return None

    def _visualize_gene_sequence(self, gene_sequence: List[Dict[str, Any]],
                                 title: str,
                                 show_plot: bool = True,
                                 save_path: Optional[str] = None) -> plt.Figure:
        """可视化基因序列"""
        G = self._build_graph(gene_sequence)

        fig = plt.figure(figsize=(12, 8))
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

        plt.title(title, fontsize=16)
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info("基因序列可视化已保存到: %s", save_path)

        if show_plot:
            plt.show()

        return fig

    def _render_gene_sequence(self, gene_sequence: List[Dict[str, Any]],
                              style: str,
                              show_plot: bool = True,
                              save_path: Optional[str] = None) -> plt.Figure:
        """渲染基因序列"""
        G = self._build_graph(gene_sequence)

        fig = plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, seed=42, k=0.5)

        node_colors = [self.colors.get(
            G.nodes[node]['type'], '#CCCCCC') for node in G.nodes()]
        node_size = 1500 if style == 'compact' else 3000
        nx.draw_networkx_nodes(G, pos, node_size=node_size,
                               node_color=node_colors, alpha=0.8)
        nx.draw_networkx_edges(G, pos, arrowstyle='->',
                               arrowsize=20, edge_color='#999999')

        labels = nx.get_node_attributes(G, 'label')
        font_size = 8 if style == 'compact' else 10
        nx.draw_networkx_labels(
            G, pos, labels, font_size=font_size, font_weight='bold')

        plt.title('模型架构渲染', fontsize=16)
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info("模型架构渲染已保存到: %s", save_path)

        if show_plot:
            plt.show()

        return fig

    def _build_graph(self, gene_sequence: List[Dict[str, Any]]) -> nx.DiGraph:
        """构建计算图"""
        G = nx.DiGraph()

        layers = []
        connections = []

        for item in gene_sequence:
            if 'type' in item and 'id' in item:
                layers.append(item)
            elif 'from_layer' in item and 'to_layer' in item:
                connections.append(item)

        for layer in layers:
            layer_id = layer['id']
            layer_type = layer['type']
            params = layer['parameters']
            G.add_node(layer_id, type=layer_type, params=params)

        for conn in connections:
            G.add_edge(conn['from_layer'], conn['to_layer'])

        return G
