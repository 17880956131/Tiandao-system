# -*- coding: utf-8 -*-
"""
Plotly 可视化模块
提供基于 Plotly 的交互式可视化功能
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, Optional

from .base import VisualizationBase


class PlotlyVisualizer(VisualizationBase):
    """Plotly 可视化器"""

    def visualize_interactive_matrix(self, matrix_data: Dict[str, Any],
                                     title: str = "交互式目标矩阵",
                                     save_path: Optional[str] = None) -> go.Figure:
        """
        创建交互式目标矩阵可视化(使用Plotly)

        Args:
            matrix_data: 矩阵数据
            title: 图表标题
            save_path: 保存路径(HTML格式)

        Returns:
            Plotly Figure对象
        """
        targets = matrix_data.get('targets', [])
        metrics = matrix_data.get('metrics', [])
        values = matrix_data.get(
            'values', np.zeros((len(targets), len(metrics))))

        # 创建交互式热力图
        fig = go.Figure(data=go.Heatmap(
            z=values,
            x=metrics,
            y=targets,
            colorscale='RdYlGn',
            showscale=True,
            text=[[f"{val:.2f}" for val in row] for row in values],
            hoverinfo='text',
            texttemplate='%{text}',
            colorbar=dict(title='完成度')
        ))

        # 设置布局
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=18, color='black'),
                x=0.5
            ),
            xaxis=dict(
                title='关键指标',
                tickangle=-45,
                tickfont=dict(size=10)
            ),
            yaxis=dict(
                title='目标',
                tickfont=dict(size=10)
            ),
            width=1000,
            height=800,
            hovermode='closest'
        )

        # 保存为HTML
        if save_path:
            fig.write_html(save_path)
            self.logger.info("交互式目标矩阵已保存到: %s", save_path)

        return fig

    def visualize_progress_gauge(self, progress_data: Dict[str, float],
                                 title: str = "目标进度仪表盘",
                                 save_path: Optional[str] = None) -> go.Figure:
        """
        创建进度仪表盘可视化

        Args:
            progress_data: 进度数据字典 {target: progress}
            title: 图表标题
            save_path: 保存路径(HTML格式)

        Returns:
            Plotly Figure对象
        """
        # 创建子图
        num_targets = len(progress_data)
        rows = (num_targets + 1) // 2
        cols = 2 if num_targets > 1 else 1

        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=list(progress_data.keys())
        )

        # 添加每个目标的仪表盘
        for i, (target, progress) in enumerate(progress_data.items(), 1):
            row = (i - 1) // cols + 1
            col = (i - 1) % cols + 1

            # 确定颜色
            if progress >= 0.8:
                color = self.colors['success']
            elif progress >= 0.5:
                color = self.colors['warning']
            else:
                color = self.colors['danger']

            # 添加仪表盘
            fig.add_trace(
                go.Indicator(
                    mode='gauge+number',
                    value=progress * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': '进度 (%)'},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': color},
                        'steps': [
                            {'range': [0, 50], 'color': self.colors['danger']},
                            {'range': [50, 80],
                                'color': self.colors['warning']},
                            {'range': [80, 100],
                                'color': self.colors['success']}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 100
                        }
                    }
                ),
                row=row,
                col=col
            )

        # 设置布局
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=18, color='black'),
                x=0.5
            ),
            width=1000,
            height=400 * rows
        )

        # 保存为HTML
        if save_path:
            fig.write_html(save_path)
            self.logger.info("目标进度仪表盘已保存到: %s", save_path)

        return fig
