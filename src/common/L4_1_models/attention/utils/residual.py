# -*- coding: utf-8 -*-
"""
统一注意力机制 - 注意力残差连接

从 unified_attention.py 拆分，处理注意力残差连接逻辑
"""

from .hardware import HardwareOptimizationConfig

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception as e:
    _logger.debug("residual 执行失败: %s", e)
    TORCH_AVAILABLE = False

hardware_config = HardwareOptimizationConfig()


class AttentionResidual(BaseModule):
    """注意力残差连接层"""

    def __init__(self, dim: int, num_layers: int = 12, 
                 use_block_attn: bool = None, block_size: int = None, 
                 hardware_optimize: bool = True):
        self.dim = dim
        self.num_layers = num_layers

        if hardware_optimize:
            opt_params = hardware_config.get_optimization_params('attention')
            self.use_block_attn = use_block_attn if use_block_attn is not None else opt_params['use_block_attn']
            self.block_size = block_size if block_size is not None else opt_params['block_size']
        else:
            self.use_block_attn = use_block_attn if use_block_attn is not None else True
            self.block_size = block_size if block_size is not None else 8

        self._apply_hardware_optimizations()

        if TORCH_AVAILABLE:
            self.query_proj = nn.Parameter(torch.randn(num_layers, dim))
            self.norm = nn.RMSNorm(dim)
            self.output_proj = nn.Linear(dim, dim)

    def _apply_hardware_optimizations(self):
        """应用硬件特定优化"""
        if hardware_config.is_intel_gpu and self.block_size > 4:
            self.block_size = 4
        elif hardware_config.is_intel_npu:
            self.block_size = 4
        elif hardware_config.is_intel_cpu:
            self.block_size = 8

    def forward(self, layer_outputs, current_layer_idx):
        """注意力残差连接前向传播"""
        if not TORCH_AVAILABLE:
            return layer_outputs[-1] if layer_outputs else None

        if len(layer_outputs) == 0:
            return layer_outputs[0]

        if self.use_block_attn:
            return self._block_attn_res(layer_outputs, current_layer_idx)
        else:
            return self._full_attn_res(layer_outputs, current_layer_idx)

    def _full_attn_res(self, layer_outputs, current_layer_idx):
        """完整的注意力残差连接"""
        if not TORCH_AVAILABLE:
            return layer_outputs[-1]

        V = torch.stack(layer_outputs)
        K = self.norm(V)
        query = self.query_proj[current_layer_idx]
        logits = torch.einsum('d, l b t d -> l b t', query, K)
        weights = logits.softmax(dim=0)
        output = torch.einsum('l b t, l b t d -> b t d', weights, V)

        return self.output_proj(output)

    def _block_attn_res(self, layer_outputs, current_layer_idx):
        """Block AttnRes - 降低计算开销"""
        if not TORCH_AVAILABLE:
            return layer_outputs[-1]

        num_blocks = (len(layer_outputs) + self.block_size - 1) // self.block_size
        block_representations = []

        for i in range(num_blocks):
            start_idx = i * self.block_size
            end_idx = min((i + 1) * self.block_size, len(layer_outputs))
            if start_idx < len(layer_outputs):
                block_sum = torch.sum(torch.stack(layer_outputs[start_idx:end_idx]), dim=0)
                block_representations.append(block_sum)

        if not block_representations:
            return layer_outputs[-1]

        V = torch.stack(block_representations)
        K = self.norm(V)
        query = self.query_proj[current_layer_idx]
        logits = torch.einsum('d, n b t d -> n b t', query, K)
        weights = logits.softmax(dim=0)
        output = torch.einsum('n b t, n b t d -> b t d', weights, V)

        return self.output_proj(output)
