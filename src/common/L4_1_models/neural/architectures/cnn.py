# -*- coding: utf-8 -*-
"""
卷积神经网络模型
"""

import torch
import torch.nn as nn
from typing import Dict, Any
from common.L3_0_base import IModel
# [P1050 修复] 模块级 _logger 需要 logging，原仅函数内导入，导入期 NameError
import logging
_logger = logging.getLogger(__name__)
try:
    from common.L5_2_services.self_optimizing.base import ModelRegistry
except ImportError as e:
    _logger.debug("cnn 执行失败: %s", e)
    # 兜底注册器 — 避免 L5 导入失败导致模块崩溃
    class ModelRegistry:
        _models = {}
        @staticmethod
        def register_model(cls, name):
            if name is None:
                name = cls.__name__
            ModelRegistry._models[name] = cls
            import logging
            logging.getLogger("cnn.registry").debug("注册模型: %s", name)


class CNN(IModel, nn.Module):
    """
    卷积神经网络模型
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化卷积神经网络

        Args:
          config: 模型配置
        """
        IModel.__init__(self)  # 先调用IModel的__init__
        nn.Module.__init__(self)  # 再调用nn.Module的__init__
        config = config or {}
        self.in_channels = config.get('in_channels', 3)
        self.num_classes = config.get('num_classes', 10)
        self.dropout = config.get('dropout', 0.1)
        self.device = config.get('device', 'cpu')

        # 构建模型
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # 计算全连接层输入维度
        self.fc_input_dim = 128 * 4 * 4  # 假设输入为32x32图像

        self.classifier = nn.Sequential(
            nn.Linear(self.fc_input_dim, 512),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(512, self.num_classes)
        )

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

        if x.dim() == 3:
            x = x.unsqueeze(0)

        with torch.no_grad():
            output = self.forward(x)
        return output.numpy()

    def get_status(self) -> Dict[str, Any]:
        """获取模型状态"""
        return {
            'initialized': self._initialized,
            'model_type': 'cnn',
            'in_channels': self.in_channels,
            'num_classes': self.num_classes,
            'device': self.device,
            'parameters': sum(p.numel() for p in self.parameters())
        }

    def shutdown(self) -> bool:
        """关闭模型"""
        self._initialized = False
        return True

    def forward(self, x):
        """
        前向传播

        Args:
          x: 输入数据

        Returns:
          模型输出
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train(self, mode=True):
        """
        设置模型为训练模式

        Args:
          mode: 是否为训练模式
        """
        self.features.train(mode)
        self.classifier.train(mode)

    def eval(self):
        """
        设置模型为评估模式
        """
        self.features.eval()
        self.classifier.eval()

    def parameters(self):
        """
        获取模型参数

        Returns:
          模型参数
        """
        return list(self.features.parameters()) + list(self.classifier.parameters())

    def state_dict(self):
        """
        获取模型状态

        Returns:
          模型状态字典
        """
        return {
            'features': self.features.state_dict(),
            'classifier': self.classifier.state_dict()
        }

    def load_state_dict(self, state_dict):
        """
        加载模型状态

        Args:
          state_dict: 模型状态字典
        """
        self.features.load_state_dict(state_dict['features'])
        self.classifier.load_state_dict(state_dict['classifier'])

    def get_config(self):
        """
        获取模型配置

        Returns:
          模型配置字典
        """
        return {
            'model_type': 'cnn',
            'in_channels': self.in_channels,
            'num_classes': self.num_classes,
            'dropout': self.dropout
        }

    def update(self, data):
        """
        更新模型

        Args:
          data: 模型数据
        """
        # 这里可以实现模型更新逻辑

    def to(self, device):
        """
        将模型移动到指定设备

        Args:
          device: 目标设备

        Returns:
          移动后的模型
        """
        self.features.to(device)
        self.classifier.to(device)
        return self


# 注册模型
ModelRegistry.register_model(CNN, 'cnn')
