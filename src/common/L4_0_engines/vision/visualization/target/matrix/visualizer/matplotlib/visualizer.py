# -*- coding: utf-8 -*-
"""
Matplotlib 可视化模块
提供基于 Matplotlib 的目标矩阵可视化功能
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import networkx as nx
from typing import Dict, Any, Optional, List

from .base import VisualizationBase


class MatplotlibVisualizer(VisualizationBase):
    """Matplotlib 可视化器"""

    def visualize_matrix_heatmap(self, matrix_data: Dict[str, Any],
                                 title: str = "目标矩阵热力图",
                                 show_plot: bool = True,
                                 save_path: Optional[str] = None) -> plt.Figure:
        """
        可视化目标矩阵热力图

        Args:
            matrix_data: 矩阵数据字典,包含目标和指标数据
            title: 图表标题
            show_plot: 是否显示图表
            save_path: 保存路径

        Returns:
            matplotlib Figure对象
        """
        # 提取目标和指标数据
        targets = matrix_data.get('targets', [])
        metrics = matrix_data.get('metrics', [])
        values = matrix_data.get(
            'values', np.zeros((len(targets), len(metrics))))

        # 创建热力图
        fig, ax = plt.subplots(figsize=(12, 8))

        # 使用seaborn创建热力图
        sns.heatmap(values,
                    annot=True,
                    fmt='.2f',
                    cmap='RdYlGn',
                    xticklabels=metrics,
                    yticklabels=targets,
                    ax=ax,
                    cbar_kws={'label': '完成度'})

        # 设置标题和标签
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('关键指标', fontsize=12)
        ax.set_ylabel('目标', fontsize=12)

        # 调整布局
        plt.tight_layout()

        # 保存图表
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info("目标矩阵热力图已保存到: %s", save_path)

        # 显示图表
        if show_plot:
            plt.show()

        return fig

    def visualize_matrix_network(self, matrix_data: Dict[str, Any],
                                 title: str = "目标矩阵网络图",
                                 show_plot: bool = True,
                                 save_path: Optional[str] = None) -> plt.Figure:
        """
        可视化目标矩阵网络图

        Args:
            matrix_data: 矩阵数据字典
            title: 图表标题
            show_plot: 是否显示图表
            save_path: 保存路径

        Returns:
            matplotlib Figure对象
        """
        # 创建网络图
        G = nx.DiGraph()

        # 添加目标节点
        targets = matrix_data.get('targets', [])
        metrics = matrix_data.get('metrics', [])
        values = matrix_data.get(
            'values', np.zeros((len(targets), len(metrics))))

        # 添加目标节点
        for target in targets:
            G.add_node(target, type='target', color=self.colors['primary'])

        # 添加指标节点
        for metric in metrics:
            G.add_node(metric, type='metric', color=self.colors['info'])

        # 添加连接边
        for i, target in enumerate(targets):
            for j, metric in enumerate(metrics):
                value = values[i, j]
                if value > 0:
                    G.add_edge(target, metric, weight=value)

        # 创建图形
        fig = plt.figure(figsize=(14, 10))

        # 使用spring布局
        pos = nx.spring_layout(G, seed=42, k=0.3)

        # 绘制节点
        target_nodes = [node for node, attrs in G.nodes(
            data=True) if attrs['type'] == 'target']
        metric_nodes = [node for node, attrs in G.nodes(
            data=True) if attrs['type'] == 'metric']

        nx.draw_networkx_nodes(G, pos, nodelist=target_nodes,
                               node_size=3000,
                               node_color=self.colors['primary'],
                               alpha=0.8,
                               label='目标')

        nx.draw_networkx_nodes(G, pos, nodelist=metric_nodes,
                               node_size=2000,
                               node_color=self.colors['info'],
                               alpha=0.8,
                               label='指标')

        # 绘制边
        edges = G.edges(data=True)
        weights = [edge[2]['weight'] for edge in edges]
        nx.draw_networkx_edges(G, pos, edgelist=edges,
                               width=[w * 2 for w in weights],
                               edge_color='#999999',
                               alpha=0.6,
                               arrowstyle='->',
                               arrowsize=20)

        # 绘制标签
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')

        # 添加图例和标题
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.legend()
        plt.axis('off')

        # 保存图表
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info("目标矩阵网络图已保存到: %s", save_path)

        # 显示图表
        if show_plot:
            plt.show()

        return fig

    def visualize_progress_timeline(self, progress_data: List[Dict[str, Any]],
                                    title: str = "目标进度时间线",
                                    show_plot: bool = True,
                                    save_path: Optional[str] = None) -> plt.Figure:
        """
        可视化目标进度时间线

        Args:
            progress_data: 进度数据列表
            title: 图表标题
            show_plot: 是否显示图表
            save_path: 保存路径

        Returns:
            matplotlib Figure对象
        """
        # 转换数据为DataFrame
        df = pd.DataFrame(progress_data)

        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 6))

        # 绘制进度曲线
        for target in df['target'].unique():
            target_data = df[df['target'] == target]
            ax.plot(target_data['timestamp'], target_data['progress'],
                    marker='o', linewidth=2, label=target)

        # 设置标题和标签
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('时间', fontsize=12)
        ax.set_ylabel('进度 (%)', fontsize=12)

        # 添加图例和网格
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax.grid(True, alpha=0.3)

        # 调整布局
        plt.tight_layout()

        # 保存图表
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info("目标进度时间线已保存到: %s", save_path)

        # 显示图表
        if show_plot:
            plt.show()

        return fig

    def visualize_dashboard(self, matrix_data: Dict[str, Any],
                            progress_data: List[Dict[str, Any]],
                            title: str = "目标矩阵仪表板",
                            show_plot: bool = True,
                            save_path: Optional[str] = None) -> plt.Figure:
        """
        创建综合仪表板,包含多个可视化图表

        Args:
            matrix_data: 矩阵数据
            progress_data: 进度数据
            title: 仪表板标题
            show_plot: 是否显示仪表板
            save_path: 保存路径

        Returns:
            matplotlib Figure对象
        """
        # 创建子图
        fig = plt.figure(figsize=(16, 12))

        # 创建热力图子图
        ax1 = fig.add_subplot(221)
        targets = matrix_data.get('targets', [])
        metrics = matrix_data.get('metrics', [])
        values = matrix_data.get(
            'values', np.zeros((len(targets), len(metrics))))

        sns.heatmap(values, annot=True, fmt='.2f', cmap='RdYlGn',
                    xticklabels=metrics, yticklabels=targets,
                    ax=ax1, cbar_kws={'label': '完成度'})
        ax1.set_title('目标矩阵热力图', fontsize=14, fontweight='bold')

        # 创建进度时间线子图
        ax2 = fig.add_subplot(222)
        df = pd.DataFrame(progress_data)
        for target in df['target'].unique():
            target_data = df[df['target'] == target]
            ax2.plot(target_data['timestamp'], target_data['progress'],
                     marker='o', linewidth=2, label=target)
        ax2.set_title('目标进度时间线', fontsize=14, fontweight='bold')
        ax2.set_xlabel('时间')
        ax2.set_ylabel('进度 (%)')
        ax2.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax2.grid(True, alpha=0.3)

        # 创建完成度统计子图
        ax3 = fig.add_subplot(223)
        completion_rates = np.mean(
            values, axis=1) if values.size > 0 else np.zeros(len(targets))
        ax3.bar(targets, completion_rates,
                color=self.colors['primary'], alpha=0.7)
        ax3.set_title('目标平均完成度', fontsize=14, fontweight='bold')
        ax3.set_xlabel('目标')
        ax3.set_ylabel('平均完成度')
        ax3.set_ylim(0, 1)
        ax3.grid(True, alpha=0.3)

        # 创建指标统计子图
        ax4 = fig.add_subplot(224)
        metric_means = np.mean(
            values, axis=0) if values.size > 0 else np.zeros(len(metrics))
        ax4.barh(metrics, metric_means, color=self.colors['info'], alpha=0.7)
        ax4.set_title('指标平均完成度', fontsize=14, fontweight='bold')
        ax4.set_xlabel('平均完成度')
        ax4.set_ylabel('指标')
        ax4.set_xlim(0, 1)
        ax4.grid(True, alpha=0.3)

        # 设置整体标题
        fig.suptitle(title, fontsize=18, fontweight='bold', y=0.98)

        # 调整布局
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)

        # 保存仪表板
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info("目标矩阵仪表板已保存到: %s", save_path)

        # 显示仪表板
        if show_plot:
            plt.show()

        return fig
