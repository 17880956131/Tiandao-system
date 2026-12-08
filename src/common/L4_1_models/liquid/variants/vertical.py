# -*- coding: utf-8 -*-
# [P427 2026-09-30] 已消除训练孤岛：移除 train_step 内自 backward / optimizer.step
# （该子模块 train_step 无外部调用方，LiquidNeuronSystem 仅用其 forward）
# 详见 docs/validation/P427_*。
"""
垂直液态神经元
处理多模态数据的深度处理
"""
import numpy as np
import torch
import torch.nn as nn
import logging
from typing import Optional, List, Dict, Any

# 兼容导入：双向注意力框架
from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
_logger = logging.getLogger(__name__)

try:
    from .bidirectional.attention.bidirectional_attention_framework import BidirectionalAttention
except ImportError as e:
    _logger.debug("vertical 执行失败: %s", e)
    from common.L4_1_models.cognitive.bidirectional.attention.framework import BidirectionalAttention

logger = logging.getLogger("VerticalLiquidNeurons")


class VerticalLiquidNeurons(nn.Module, BaseModule):
    """垂直液态神经元
    
    处理多模态数据的深度处理
    - 双向注意力机制
    - 序列和深度信息流
    - 预测生成
    """
    
    def __init__(self, hidden_dim: int = 64, input_dim: int = 128,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.neurons = []
        self.unified_attention = BidirectionalAttention(
            self.hidden_dim, self.hidden_dim) if BidirectionalAttention else None
        self.bidirectional_flow = BidirectionalAttention(
            self.hidden_dim, self.hidden_dim) if BidirectionalAttention else None

        # 配置驱动的可学习层构建
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={
                'input_dim': input_dim,
                'hidden_dim': hidden_dim
            }
        )
    
    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — 垂直深度处理层"""
        return [
            {
                'name': 'vertical_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}'
                }
            },
            {
                'name': 'depth_norm',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${hidden_dim}'
                }
            },
            {
                'name': 'prediction_head',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${hidden_dim}'
                }
            }
        ]
    
    def forward(self, x):
        """PyTorch 前向传播: 垂直深度处理"""
        projected = self.vertical_projection(x)
        normalized = self.depth_norm(projected)
        prediction = self.prediction_head(normalized)
        return prediction

    def train_step(self, batch: dict, global_step: int):
        """[P441] P373 协议签名：(batch, global_step)，反向传播由全脑引擎统一调度

        兼容旧调用：batch 可为 dict（含 x/target）或原始张量（直接作为 x）。
        缺失输入 → 零损失降级。
        """
        from common.L1_0_definitions.trainer_types import TrainStepResult
        if isinstance(batch, dict):
            # [P573] P0-2 标准键名：brain_state 优先，兼容 x（旧接口）
            x = batch.get("brain_state")
            if x is None:
                x = batch.get("x")
            target = batch.get("target")
        else:
            x = batch
            target = None
        if x is None or (torch.is_tensor(x) and x.numel() == 0):
            dev = self._first_dev()
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_input"})
        self.train()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        out = self.forward(x)
        if target is None:
            target = x.detach()
            if target.size(-1) != out.size(-1):
                if target.size(-1) > out.size(-1):
                    target = target[..., :out.size(-1)]
                else:
                    target = torch.nn.functional.pad(
                        target, (0, out.size(-1) - target.size(-1)))
        loss = nn.functional.mse_loss(out, target)
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()), "name": "vertical_liquid"})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    def process(self, data):
        """处理数据
        
        Args:
            data: 多模态数据字典
            
        Returns:
            处理结果字典
        """
        processed = {}
        for modality, modality_data in data.items():
            if modality_data is not None and (
                isinstance(modality_data, np.ndarray) and modality_data.size > 0 or 
                not isinstance(modality_data, np.ndarray)
            ):
                features = self._extract_features(modality_data)
                sequence_features = torch.tensor(
                    features).unsqueeze(0).unsqueeze(0)

                torch.stack(
                    [sequence_features.squeeze(0) for _ in range(3)], dim=1)

                with torch.no_grad():
                    if self.bidirectional_flow:
                        features_np = np.array(features) if isinstance(features, list) else features
                        bidirectional_output_np = self.bidirectional_flow.forward(
                            features_np.reshape(1, -1)
                        )
                        bidirectional_output = {
                            'transformed': torch.from_numpy(bidirectional_output_np) 
                                if isinstance(bidirectional_output_np, np.ndarray) 
                                else torch.randn(1, self.hidden_dim),
                            'flow_weights': {
                                'sequence': torch.tensor(0.5),
                                'depth': torch.tensor(0.5)
                            }
                        }
                    else:
                        bidirectional_output = {
                            'transformed': torch.randn(1, self.hidden_dim),
                            'flow_weights': {
                                'sequence': torch.tensor(0.5),
                                'depth': torch.tensor(0.5)
                            }
                        }

                prediction = self._generate_prediction(bidirectional_output)
                processed[modality] = {
                    'transformed': bidirectional_output['transformed'],
                    'prediction': prediction,
                    'flow_weights': {
                        'sequence': bidirectional_output['flow_weights']['sequence'].item(),
                        'depth': bidirectional_output['flow_weights']['depth'].item()
                    }
                }
        return processed

    def _extract_features(self, modality_data):
        """提取特征
        
        Args:
            modality_data: 模态数据
            
        Returns:
            特征列表
        """
        features = []
        if isinstance(modality_data, dict):
            for key, value in modality_data.items():
                if isinstance(value, (int, float)):
                    features.append(value)
                elif isinstance(value, list):
                    features.extend(
                        [x for x in value if isinstance(x, (int, float))])
                elif hasattr(value, '__len__'):
                    features.append(len(value))

        if len(features) < self.hidden_dim:
            features.extend([0] * (self.hidden_dim - len(features)))
        else:
            features = features[:self.hidden_dim]

        return features

    def _generate_prediction(self, transformed_data):
        """生成预测
        
        Args:
            transformed_data: 转换后的数据
            
        Returns:
            预测值
        """
        if isinstance(transformed_data, dict):
            if 'fused_features' in transformed_data:
                fused_features = transformed_data['fused_features']
                if hasattr(fused_features, 'cpu'):
                    fused_features = fused_features.cpu().numpy()
                return float(np.mean(fused_features))
            elif 'transformed' in transformed_data:
                transformed = transformed_data['transformed']
                if hasattr(transformed, 'cpu'):
                    transformed = transformed.cpu().numpy()
                return float(np.mean(transformed))
        return 0.5
