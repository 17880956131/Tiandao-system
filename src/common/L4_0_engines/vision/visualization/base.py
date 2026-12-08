# -*- coding: utf-8 -*-
"""
Visualization Base - 公共基类、颜色常量、类型定义（源头文件）
"""
from common.L3_0_base import BaseModule
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

# 统一节点颜色方案（所有渲染器共享）
NODE_COLORS: Dict[str, str] = {
    'input': '#4CAF50',
    'output': '#2196F3',
    'conv2d': '#FF9800',
    'dense': '#9C27B0',
    'flatten': '#607D8B',
    'maxpool2d': '#795548',
    'relu': '#FF5722',
    'softmax': '#E91E63',
}

# 高亮颜色
HIGHLIGHT_COLOR = '#FF6B6B'
DEFAULT_COLOR = '#CCCCCC'


def make_node_label(layer_type: str,
                    params: Dict[str, Any],
                    style: str = 'standard') -> str:
    """根据样式生成节点标签（所有渲染器共用）"""
    if style == 'compact':
        return layer_type
    elif style == 'detailed':
        label = f"Layer: {layer_type}\n"
        mapping = {
            'input': f"Input Shape: {params.get('shape', 'N/A')}",
            'output': f"Output Units: {params.get('units', 'N/A')}",
            'conv2d': f"Filters: {params.get('filters', 'N/A')}\n"
                       f"Kernel: {params.get('kernel_size', 'N/A')}",
            'dense': f"Units: {params.get('units', 'N/A')}",
            'maxpool2d': f"Pool Size: {params.get('pool_size', 'N/A')}",
        }
        label += mapping.get(layer_type, "")
        return label
    else:
        # standard
        label = f"{layer_type}\n"
        if layer_type == 'input':
            label += f"shape: {params.get('shape', 'N/A')}"
        elif layer_type == 'output':
            label += f"units: {params.get('units', 'N/A')}"
        elif layer_type == 'conv2d':
            label += f"filters: {params.get('filters', 'N/A')}"
        elif layer_type == 'dense':
            label += f"units: {params.get('units', 'N/A')}"
        elif layer_type == 'maxpool2d':
            label += f"pool: {params.get('pool_size', 'N/A')}"
        return label


class VisualizationError(Exception):
    """可视化模块通用异常"""


class ParserNotReadyError(VisualizationError):
    """LISP 解析器未初始化"""


class VisualizationBase(BaseModule):
    """可视化器基类（占位实现）"""

    def __init__(self):
        self.config = {}

    def visualize(self, data: Any, **kwargs):
        raise NotImplementedError
