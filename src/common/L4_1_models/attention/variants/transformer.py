# -*- coding: utf-8 -*-
"""
统一注意力机制 - Transformer层

从 unified_attention.py 拆分，处理Transformer层和模型逻辑
"""

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
try:
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception as e:
    _logger.debug("transformer 执行失败: %s", e)
    TORCH_AVAILABLE = False

from ..utils.residual import AttentionResidual
from ..utils.hardware import HardwareOptimizationConfig

hardware_config = HardwareOptimizationConfig()


class AttnResTransformerLayer(BaseModule):
    """集成AttnRes的Transformer层"""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, mlp_dim: int = None):
        if TORCH_AVAILABLE:
            super().__init__()

        self.dim = dim
        self.mlp_dim = mlp_dim or dim * 4

        if TORCH_AVAILABLE:
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.norm1 = nn.LayerNorm(dim)

            self.mlp = nn.Sequential(
                nn.Linear(dim, self.mlp_dim),
                nn.GELU(),
                nn.Linear(self.mlp_dim, dim)
            )
            self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        """Transformer层前向传播"""
        if not TORCH_AVAILABLE:
            return x

        attn_output, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_output)

        mlp_output = self.mlp(x)
        x = self.norm2(x + mlp_output)

        return x


class AttnResTransformer(BaseModule):
    """集成AttnRes的Transformer模型"""

    def __init__(self, dim: int = 512, depth: int = 12, heads: int = 8,
                 dim_head: int = 64, mlp_dim: int = None, use_block_attn: bool = None, 
                 hardware_optimize: bool = True):
        if TORCH_AVAILABLE:
            super().__init__()

        self.dim = dim
        self.depth = depth

        opt_params = {}
        if hardware_optimize:
            opt_params = hardware_config.get_optimization_params('transformer')

        if use_block_attn is None and hardware_optimize:
            use_block_attn = opt_params['use_block_attn']
        elif use_block_attn is None:
            use_block_attn = True

        if TORCH_AVAILABLE:
            self.layers = []
            for _ in range(depth):
                self.layers.append(AttnResTransformerLayer(
                    dim, heads, dim_head, mlp_dim))
        else:
            self.layers = []

        self.attn_res = AttentionResidual(
            dim, depth, use_block_attn, hardware_optimize=hardware_optimize)

        self.layer_outputs = []

    def forward(self, x):
        """Transformer前向传播,集成AttnRes"""
        self.layer_outputs.clear()

        if not TORCH_AVAILABLE:
            return x

        for i, layer in enumerate(self.layers):
            x = layer(x)
            self.layer_outputs.append(x.clone())

            if i > 0:
                attn_res_output = self.attn_res(self.layer_outputs, i)
                x = x + attn_res_output

        return x

    def reset_cache(self):
        """重置层输出缓存"""
        self.layer_outputs.clear()
