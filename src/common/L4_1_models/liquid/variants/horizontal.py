# -*- coding: utf-8 -*-
# [P427 2026-09-30] 已消除训练孤岛：移除 train_step 内自 backward / optimizer.step
# （该子模块 train_step 无外部调用方，LiquidNeuronSystem 仅用其 forward）
# 详见 docs/validation/P427_*。
"""
水平液态神经元
处理多模态数据的横向整合
"""
import numpy as np
import torch
import torch.nn as nn
import logging
from typing import Optional, List, Dict, Any
from .pca import IncrementalPCA
from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("HorizontalLiquidNeurons")


class HorizontalLiquidNeurons(nn.Module, BaseModule):
    """水平液态神经元
    
    处理多模态数据的横向整合
    - 特征提取
    - 增量PCA降维
    - 神经元激活
    """
    
    def __init__(self, input_dim: int = 128, n_components: int = 10,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        self.input_dim = input_dim
        self.neurons = []
        self.connections = {}
        self.pca = IncrementalPCA(n_components=n_components)

        # 配置驱动的可学习层构建
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={
                'input_dim': input_dim,
                'n_components': n_components,
                'hidden_dim': input_dim
            }
        )
    
    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — 水平整合投影层"""
        return [
            {
                'name': 'cross_modal_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}'
                }
            },
            {
                'name': 'integration_norm',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${hidden_dim}'
                }
            }
        ]
    
    def forward(self, x):
        """PyTorch 前向传播: 跨模态特征整合"""
        projected = self.cross_modal_projection(x)
        normalized = self.integration_norm(projected)
        return normalized

    def train_step(self, batch: dict, global_step: int):
        """[P441] P373 协议签名：(batch, global_step)，反向传播由全脑引擎统一调度

        兼容旧调用：batch 可为 dict（含 x/target）或原始张量（直接作为 x）。
        缺失输入 → 零损失降级。
        """
        from common.L1_0_definitions.trainer_types import TrainStepResult
        if isinstance(batch, dict):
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
            metrics={"loss": float(loss.detach()), "name": "horizontal_liquid"})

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
                reduced_features = self._reduce_dimension(features)
                activation = self._activate_neurons(reduced_features)
                processed[modality] = {
                    'features': features,
                    'reduced_features': reduced_features,
                    'activation': activation
                }
        return processed

    def _extract_features(self, modality_data):
        """提取特征
        
        Args:
            modality_data: 模态数据
            
        Returns:
            特征数组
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
        return np.array(features) if features else np.array([0])

    def _reduce_dimension(self, features):
        """降维
        
        Args:
            features: 特征数组
            
        Returns:
            降维后的特征
        """
        if len(features) >= 10:
            feature_matrix = features.reshape(1, -1)
            self.pca.partial_fit(feature_matrix)
            return self.pca.transform(feature_matrix)[0]
        return features

    def _activate_neurons(self, features):
        """激活神经元
        
        Args:
            features: 特征数组
            
        Returns:
            激活值
        """
        activation = np.tanh(features)
        return activation
