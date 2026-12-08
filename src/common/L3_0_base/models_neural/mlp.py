# -*- coding: utf-8 -*-
"""
多层感知机模型（含残差连接）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
from common.L3_0_base import IModel
from ..models_base.model_factory import ModelRegistry
from ..base.model.config.manager import get_model_default_config


def register_model(model_type, model_class):
    """注册模型的兼容函数"""
    ModelRegistry.register_model(model_class, model_type)


class MLP(IModel, nn.Module):
    """
    多层感知机模型（含残差连接）
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化多层感知机（含残差连接）

        Args:
          config: 模型配置，如未提供则使用默认配置
        """
        IModel.__init__(self)  # 先调用IModel的__init__
        nn.Module.__init__(self)  # 再调用nn.Module的__init__
        
        # 尝试从配置管理器加载默认配置
        default_config = get_model_default_config('mlp')
        
        # 合并用户配置和默认配置
        merged_config = {**default_config, **(config or {})}
        
        self.input_dim = merged_config.get('input_dim', 128)
        self.hidden_dims = merged_config.get('hidden_dims', [256, 128])
        self.output_dim = merged_config.get('output_dim', 10)
        self.dropout = merged_config.get('dropout', 0.1)
        self.device = merged_config.get('device', 'cpu')

        # 构建带残差的层
        self.layers = nn.ModuleList()
        self.residual_projs = nn.ModuleList()
        current_dim = self.input_dim

        for hidden_dim in self.hidden_dims:
            self.layers.append(nn.Linear(current_dim, hidden_dim))
            if current_dim != hidden_dim:
                self.residual_projs.append(nn.Linear(current_dim, hidden_dim))
            else:
                self.residual_projs.append(nn.Identity())
            current_dim = hidden_dim

        self.dropout_layer = nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity()
        self.output_layer = nn.Linear(current_dim, self.output_dim)

    def initialize(self, config: Dict[str, Any] = None) -> bool:
        """初始化模型"""
        if config:
            self._config.update(config)
        self._initialized = True
        self.eval()
        return True

    def process(self, input_data: Any) -> Any:
        """处理输入数据"""
        if isinstance(input_data, torch.Tensor):
            x = input_data
        else:
            x = torch.FloatTensor(input_data)

        if x.dim() == 1:
            x = x.unsqueeze(0)

        with torch.no_grad():
            output = self.forward(x)
        return output.numpy()

    def get_status(self) -> Dict[str, Any]:
        """获取模型状态"""
        return {
            'initialized': self._initialized,
            'model_type': 'mlp',
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'output_dim': self.output_dim,
            'device': self.device,
            'parameters': sum(p.numel() for p in self.parameters())
        }

    def shutdown(self) -> bool:
        """关闭模型"""
        self._initialized = False
        return True

    def forward(self, x):
        """
        前向传播（含残差连接）

        Args:
          x: 输入数据

        Returns:
          模型输出
        """
        for layer, proj in zip(self.layers, self.residual_projs):
            residual = proj(x)
            x = F.relu(layer(x)) + residual
            x = self.dropout_layer(x)
        return self.output_layer(x)

    def get_config(self):
        """
        获取模型配置

        Returns:
          模型配置字典
        """
        return {
            'model_type': 'mlp',
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'output_dim': self.output_dim,
            'dropout': self.dropout
        }

    def update(self, data):
        """
        更新模型

        Args:
          data: 模型数据
        """


# 注册模型
register_model('mlp', MLP)
