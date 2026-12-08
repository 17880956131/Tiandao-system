# -*- coding: utf-8 -*-
"""增强液态神经元和矩阵优化器 Mixin"""

import torch
import torch.nn as nn
from common.L2_0_tools.modeling.weights.synchronization.manager import WeightSynchronizationManager
from common.L4_1_models.liquid import LiquidNeuronSystem


from common.L3_0_base import BaseModule
class EnhancedLiquidMixin(BaseModule):
    """增强液态神经元综合"""

    def init_liquid(self, input_size=256, hidden_size=512):
        self.base_liquid = LiquidNeuronSystem(input_size, hidden_size)
        self.horizontal_weight = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.02)
        self.vertical_weight = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.02)
        self.coord_weight = torch.randn(hidden_size, hidden_size) * 0.01
        self.coord_bias = torch.zeros(hidden_size)

    def process_liquid(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_liquid(x) if self.base_liquid else x

    def apply_horizontal(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.horizontal_weight)

    def apply_vertical(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.vertical_weight)

    def coordinate(self, h: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(h + v, self.coord_weight) + self.coord_bias


class MatrixOptimizerMixin(BaseModule):
    """矩阵优化器"""

    def init_optimizer(self):
        self.weight_syncer = WeightSynchronizationManager(is_server=False)

    def _compress_weights(self):
        with torch.no_grad():
            if hasattr(self.concept_matrix, 'unified_matrix'):
                mat = self.concept_matrix.unified_matrix
                threshold = torch.quantile(mat.abs().float(), 0.1)
                mat[mat.abs() < threshold] = 0

    def optimize_storage(self):
        self._compress_weights()
        return True

    def prune_matrix(self, sparsity=0.3):
        with torch.no_grad():
            if hasattr(self.concept_matrix, 'unified_matrix'):
                mat = self.concept_matrix.unified_matrix
                k = int(mat.numel() * (1 - sparsity))
                threshold = torch.topk(mat.abs().flatten().float(), k).values[-1]
                mat[mat.abs() < threshold] = 0
        return True

    def quantize_matrix(self, bits=8):
        with torch.no_grad():
            if hasattr(self.concept_matrix, 'unified_matrix'):
                mat = self.concept_matrix.unified_matrix.float()
                scale = mat.abs().max() / (2 ** (bits - 1) - 1)
                if scale > 0:
                    self.concept_matrix.unified_matrix = (torch.round(mat / scale) * scale).half()
        return True
