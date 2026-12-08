# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
import numpy as np


from common.L3_0_base import BaseModule
class CrossLayerRouter(nn.Module):
    """跨层次智能路由器"""

    def __init__(self, hidden_dim: int, num_layers: int = 9):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 层间连接权重
        self.layer_connections = nn.Parameter(torch.randn(
            num_layers, num_layers, hidden_dim, hidden_dim) * 0.1)

        # 路由决策网络
        self.router_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_layers),
            nn.Softmax(dim=-1)
        )

    def forward(self, layer_features: Dict[int, torch.Tensor], source_layer: int) -> Dict[int, torch.Tensor]:
        """智能路由信息到其他层

        Args:
            layer_features: 各层的特征 {layer_id: features}
            source_layer: 源层ID

        Returns:
            路由到各层的信息
        """
        routed_info = {}
        source_features = layer_features[source_layer]

        for target_layer in range(self.num_layers):
            if target_layer != source_layer:
                # 计算路由权重
                context = torch.cat([source_features, layer_features.get(
                    target_layer, torch.zeros_like(source_features))], dim=-1)
                routing_weights = self.router_network(context)

                # 应用层间连接
                connection_weights = self.layer_connections[source_layer, target_layer]
                routed_features = F.linear(source_features, connection_weights)

                # 根据路由权重调整
                routed_features = routed_features * \
                    routing_weights[:, target_layer].unsqueeze(-1)
                routed_info[target_layer] = routed_features

        return routed_info


class DynamicIntegrationNetwork(nn.Module):
    """动态整合网络"""

    def __init__(self, hidden_dim: int, num_layers: int = 9):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 整合权重网络
        self.integration_weights = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_layers),
            nn.Softmax(dim=-1)
        )

        # 特征融合网络
        self.fusion_network = nn.Sequential(
            nn.Linear(hidden_dim * num_layers, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, layer_features: Dict[int, torch.Tensor]) -> torch.Tensor:
        """动态整合各层特征

        Args:
            layer_features: 各层的特征 {layer_id: features}

        Returns:
            整合后的特征
        """
        # 收集所有层的特征
        all_features = []
        layer_ids = sorted(layer_features.keys())

        for layer_id in layer_ids:
            all_features.append(layer_features[layer_id])

        # 计算整合权重
        reference_feature = all_features[0]  # 使用第一层作为参考
        integration_weights = self.integration_weights(reference_feature)

        # 加权整合特征
        weighted_features = []
        for i, features in enumerate(all_features):
            if i < len(layer_ids):
                weight = integration_weights[:, i].unsqueeze(-1)
                weighted_features.append(features * weight)

        # 拼接并融合
        concatenated = torch.cat(weighted_features, dim=-1)
        fused_features = self.fusion_network(concatenated)

        return fused_features


class HierarchicalAttention(nn.Module):
    """层次注意力机制"""

    def __init__(self, hidden_dim: int, num_layers: int = 9):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 层次查询投影
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)

        # 注意力缩放因子
        self.scale = hidden_dim ** -0.5

    def forward(self, layer_features: Dict[int, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        """层次注意力计算

        Args:
            layer_features: 各层的特征 {layer_id: features}
            query: 查询向量

        Returns:
            注意力加权后的特征
        """
        # 收集所有层的特征并排序
        layer_ids = sorted(layer_features.keys())
        values = torch.stack([layer_features[layer_id]
                             for layer_id in layer_ids], dim=1)

        # 计算查询、键、值
        query = self.query_proj(query).unsqueeze(1)
        keys = self.key_proj(values)
        values = self.value_proj(values)

        # 计算注意力分数
        attention_scores = torch.matmul(
            query, keys.transpose(-2, -1)) * self.scale

        # 计算注意力权重
        attention_weights = F.softmax(attention_scores, dim=-1)

        # 应用注意力权重
        attended_values = torch.matmul(attention_weights, values).squeeze(1)

        return attended_values


class CrossLayerIntegrator(BaseModule):
    """跨层次整合器"""

    def __init__(self, hidden_dim: int = 512, num_layers: int = 9):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 创建组件
        self.router = CrossLayerRouter(hidden_dim, num_layers)
        self.integrator = DynamicIntegrationNetwork(hidden_dim, num_layers)
        self.hierarchical_attention = HierarchicalAttention(
            hidden_dim, num_layers)

        # 设备管理
        # [DeviceRole-P1 2026-08-18] 硬编码设备收口
        from common.L2_0_tools.hardware.device_role import resolve_device_default
        self.device = torch.device(resolve_device_default(None, "training.liquid_integrator"))
        self.router.to(self.device)
        self.integrator.to(self.device)
        self.hierarchical_attention.to(self.device)

    def route_information(self, layer_features: Dict[int, torch.Tensor], source_layer: int) -> Dict[int, torch.Tensor]:
        """智能路由信息

        Args:
            layer_features: 各层的特征
            source_layer: 源层ID

        Returns:
            路由结果
        """
        # 转换为张量并移动到设备
        tensor_features = {}
        for layer_id, features in layer_features.items():
            if isinstance(features, np.ndarray):
                tensor_features[layer_id] = torch.tensor(
                    features, dtype=torch.float32).to(self.device)
            else:
                tensor_features[layer_id] = features.to(self.device)

        # 执行路由
        with torch.no_grad():
            routed_info = self.router(tensor_features, source_layer)

        return routed_info

    def integrate_features(self, layer_features: Dict[int, torch.Tensor]) -> torch.Tensor:
        """动态整合特征

        Args:
            layer_features: 各层的特征

        Returns:
            整合后的特征
        """
        # 转换为张量并移动到设备
        tensor_features = {}
        for layer_id, features in layer_features.items():
            if isinstance(features, np.ndarray):
                tensor_features[layer_id] = torch.tensor(
                    features, dtype=torch.float32).to(self.device)
            else:
                tensor_features[layer_id] = features.to(self.device)

        # 执行整合
        with torch.no_grad():
            integrated = self.integrator(tensor_features)

        return integrated

    def query_hierarchy(self, layer_features: Dict[int, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        """查询层次结构

        Args:
            layer_features: 各层的特征
            query: 查询向量

        Returns:
            查询结果
        """
        # 转换为张量并移动到设备
        tensor_features = {}
        for layer_id, features in layer_features.items():
            if isinstance(features, np.ndarray):
                tensor_features[layer_id] = torch.tensor(
                    features, dtype=torch.float32).to(self.device)
            else:
                tensor_features[layer_id] = features.to(self.device)

        if isinstance(query, np.ndarray):
            query_tensor = torch.tensor(
                query, dtype=torch.float32).to(self.device)
        else:
            query_tensor = query.to(self.device)

        # 执行层次查询
        with torch.no_grad():
            result = self.hierarchical_attention(tensor_features, query_tensor)

        return result

    def process_hierarchical_data(self, hierarchical_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理层次化数据

        Args:
            hierarchical_data: 层次化数据

        Returns:
            处理结果
        """
        # 提取各层特征
        layer_features = {}
        for layer_name, layer_data in hierarchical_data.items():
            if 'features' in layer_data:
                layer_id = self._get_layer_id(layer_name)
                layer_features[layer_id] = layer_data['features']

        # 动态整合
        integrated_features = self.integrate_features(layer_features)

        # 路由重要信息
        routed_info = {}
        for layer_id in layer_features:
            routed_from_layer = self.route_information(
                layer_features, layer_id)
            routed_info[layer_id] = routed_from_layer

        return {
            'integrated_features': integrated_features.cpu().numpy(),
            'routed_information': routed_info,
            'layer_count': len(layer_features)
        }

    def _get_layer_id(self, layer_name: str) -> int:
        """将层名转换为层ID"""
        layer_mapping = {
            'layer_0': 0, 'layer_1': 1, 'layer_2': 2, 'layer_3': 3,
            'layer_4': 4, 'layer_5': 5, 'layer_6': 6, 'layer_7': 7, 'layer_8': 8,
        }
        return layer_mapping.get(layer_name, 0)


def main():
    """测试跨层次整合器"""
    integrator = CrossLayerIntegrator(hidden_dim=128, num_layers=9)

    # 创建测试数据
    batch_size = 2
    layer_features = {}
    for layer_id in range(9):
        layer_features[layer_id] = torch.randn(batch_size, 128)

    # 测试路由
    routed = integrator.route_information(layer_features, 4)
    print(f"路由到 {len(routed)} 个目标层")

    # 测试整合
    integrated = integrator.integrate_features(layer_features)
    print(f"整合特征形状: {integrated.shape}")

    # 测试层次查询
    query = torch.randn(batch_size, 128)
    query_result = integrator.query_hierarchy(layer_features, query)
    print(f"层次查询结果形状: {query_result.shape}")


if __name__ == "__main__":
    main()
