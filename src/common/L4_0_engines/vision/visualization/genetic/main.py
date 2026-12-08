# -*- coding: utf-8 -*-
"""
遗传可视化器 - 整合主模块

整合 vis_config、vis_sequence、vis_segment、vis_architecture
"""


import logging
from typing import List, Dict, Any, Optional

from .config import GeneticVisConfig
from .sequence import SequenceVisualizer
from .segment import SegmentVisualizer
from common.L3_0_base import BaseModule


class ArchitectureRenderer:
    """占位实现 — 原 visual.py 中的空壳已删除"""
    def __init__(self, colors):
        self.colors = colors


class GeneticVisualizer(BaseModule):
    """遗传编码可视化器"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config = GeneticVisConfig()
        self.colors = self.config.colors
        self.lisp_parser = self.config.lisp_parser

        self.sequence_visualizer = SequenceVisualizer(self.colors)
        self.segment_visualizer = SegmentVisualizer(self.colors)
        self.architecture_renderer = ArchitectureRenderer(self.colors)

    def visualize_gene_sequence(self, gene_sequence: List[Dict[str, Any]],
                                show_plot: bool = True,
                                save_path: Optional[str] = None):
        """可视化基因序列"""
        return self.sequence_visualizer.visualize_gene_sequence(
            gene_sequence, show_plot, save_path)

    def visualize_segment(self, gene_sequence: List[Dict[str, Any]],
                          start_layer: int,
                          end_layer: Optional[int] = None,
                          show_plot: bool = True,
                          save_path: Optional[str] = None):
        """可视化基因序列的选段"""
        return self.segment_visualizer.visualize_segment(
            gene_sequence, start_layer, end_layer, show_plot, save_path)

    def render_architecture(self, gene_sequence: List[Dict[str, Any]],
                            style: str = 'standard',
                            show_plot: bool = True,
                            save_path: Optional[str] = None):
        """渲染架构为图形化展示"""
        return self.architecture_renderer.render_architecture(
            gene_sequence, style, show_plot, save_path)

    def compare_architectures(self, gene_sequence1: List[Dict[str, Any]],
                              gene_sequence2: List[Dict[str, Any]],
                              title1: str = "架构1",
                              title2: str = "架构2",
                              show_plot: bool = True,
                              save_path: Optional[str] = None):
        """比较两个架构"""
        return self.architecture_renderer.compare_architectures(
            gene_sequence1, gene_sequence2, title1, title2, show_plot, save_path)
