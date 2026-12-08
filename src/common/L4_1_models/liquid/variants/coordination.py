# -*- coding: utf-8 -*-
# [P427 2026-09-30] 已消除训练孤岛：移除 train_step 内自 backward / optimizer.step
# （该子模块 train_step 无外部调用方，LiquidNeuronSystem 仅用其 forward）
# 详见 docs/validation/P427_*。
"""
液态协调引擎
整合水平和垂直处理结果
"""
import numpy as np
import torch
import torch.nn as nn
import logging
from typing import Optional, List, Dict, Any


from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("LiquidCoordinationEngine")


class LiquidCoordinationEngine(nn.Module, BaseModule):
    """(P37 审计：项目共约100个Engine类。LiquidCoordinationEngine是液态协调引擎，整合水平和垂直处理结果，管理液态计算中的多尺度协调。)

    整合水平和垂直处理结果
    - 神经网络整合特征
    - 置信度计算
    - 结果融合
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'fc1',
                'type': 'Linear',
                'args': {'in_features': 64, 'out_features': 64}
            },
            {
                'name': 'fc2',
                'type': 'Linear',
                'args': {'in_features': 64, 'out_features': 32}
            },
            {
                'name': 'fc3',
                'type': 'Linear',
                'args': {'in_features': 32, 'out_features': 16}
            },
        ]
    
    def __init__(self, layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self._kmeans = None
        self.hidden_dim = 64

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
        ModuleBuilder.build_layers(self, layer_config)

    @property
    def kmeans(self):
        """延迟初始化 KMeans，避免导入 sklearn 导致启动慢"""
        if self._kmeans is None:
            from sklearn.cluster import KMeans
            self._kmeans = KMeans(n_clusters=5)
        return self._kmeans

    @kmeans.setter
    def kmeans(self, value):
        self._kmeans = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        out = self.fc3(h)
        return out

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
            target = torch.zeros(out.shape, device=x.device)
        loss = nn.functional.mse_loss(out, target)
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()), "name": "liquid_coordination"})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    def coordinate(self, horizontal_data, vertical_data):
        """协调处理结果
        
        Args:
            horizontal_data: 水平处理结果
            vertical_data: 垂直处理结果
            
        Returns:
            统一处理结果
        """
        unified_data = {}

        for modality in set(horizontal_data.keys()) | set(vertical_data.keys()):
            h_data = horizontal_data.get(modality, {})
            v_data = vertical_data.get(modality, {})

            horizontal_features = h_data.get('reduced_features', np.array([0]))
            vertical_features = self._extract_vertical_features(v_data)

            integrated_features = self._integrate_features(
                horizontal_features, vertical_features)

            flow_weights = v_data.get(
                'flow_weights', {'sequence': 0.5, 'depth': 0.5})

            unified_data[modality] = {
                'horizontal_activation': h_data.get('activation', []),
                'vertical_prediction': v_data.get('prediction', 0.5),
                'integrated_features': integrated_features,
                'flow_weights': flow_weights,
                'confidence_score': self._calculate_confidence(horizontal_features, vertical_features)
            }

        return unified_data

    def _extract_vertical_features(self, v_data):
        """提取垂直特征
        
        Args:
            v_data: 垂直处理数据
            
        Returns:
            特征数组
        """
        if 'transformed' in v_data:
            transformed = v_data['transformed']
            if isinstance(transformed, dict):
                if 'fused_features' in transformed:
                    features = transformed['fused_features']
                    if hasattr(features, 'cpu'):
                        features = features.cpu().numpy()
                    return features.flatten()[:32]
            elif hasattr(transformed, 'cpu'):
                return transformed.cpu().numpy().flatten()[:32]
            elif isinstance(transformed, np.ndarray):
                return transformed.flatten()[:32]
        return np.array([0] * 32)

    def _integrate_features(self, h_features, v_features):
        """整合特征
        
        Args:
            h_features: 水平特征
            v_features: 垂直特征
            
        Returns:
            整合后的特征
        """
        h_padded = np.pad(h_features, (0, max(0, 32 - len(h_features))))[:32]
        v_padded = np.pad(v_features, (0, max(0, 32 - len(v_features))))[:32]

        combined = np.concatenate([h_padded, v_padded])

        with torch.no_grad():
            tensor = torch.tensor(combined, dtype=torch.float32).unsqueeze(0)
            integrated = self.forward(tensor).cpu().numpy().flatten()

        return integrated

    def _calculate_confidence(self, h_features, v_features):
        """计算置信度
        
        Args:
            h_features: 水平特征
            v_features: 垂直特征
            
        Returns:
            置信度分数
        """
        h_norm = np.linalg.norm(h_features) if len(h_features) > 0 else 0
        v_norm = np.linalg.norm(v_features) if len(v_features) > 0 else 0

        if h_norm + v_norm == 0:
            return 0.5

        confidence = (h_norm * 0.3 + v_norm * 0.7) / (h_norm + v_norm)
        return float(min(1.0, max(0.0, confidence)))
