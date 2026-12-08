# -*- coding: utf-8 -*-
"""
循环神经网络模型
"""

from typing import Dict, Any
from common.L1_0_definitions.brand import get_logger

import torch
import torch.nn as nn
from common.L3_0_base import IModel
import logging
_logger = logging.getLogger(__name__)

# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L4_1_models.base.model_factory import ModelRegistry
except ImportError as e:
    _logger.debug("rnn 执行失败: %s", e)
    ModelRegistry = None


class RNN(IModel, nn.Module):
    """
    循环神经网络模型
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化循环神经网络

        Args:
          config: 模型配置
        """
        IModel.__init__(self)
        nn.Module.__init__(self)
        config = config or {}
        self.input_dim = config.get('input_dim', 128)
        self.hidden_dim = config.get('hidden_dim', 256)
        self.output_dim = config.get('output_dim', 10)
        self.num_layers = config.get('num_layers', 2)
        self.bidirectional = config.get('bidirectional', False)
        self.dropout = config.get('dropout', 0.1)
        self.device = config.get('device', 'cpu')

        self.rnn = nn.RNN(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=self.dropout if self.num_layers > 1 else 0
        )

        self.fc = nn.Linear(
            self.hidden_dim * (2 if self.bidirectional else 1),
            self.output_dim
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

        if x.dim() == 1:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 2:
            x = x.unsqueeze(0)

        with torch.no_grad():
            output = self.forward(x)
        return output.squeeze().numpy()

    def get_status(self) -> Dict[str, Any]:
        """获取模型状态"""
        return {
            'initialized': self._initialized,
            'model_type': 'rnn',
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
            'num_layers': self.num_layers,
            'bidirectional': self.bidirectional,
            'device': self.device,
            'parameters': sum(p.numel() for p in self.parameters())
        }

    def shutdown(self) -> bool:
        """关闭模型"""
        self._initialized = False
        return True

    def forward(self, x):
        """前向传播"""
        out, _ = self.rnn(x)
        out = self.fc(out)
        return out

    def train(self, mode=True):
        """设置训练模式"""
        self.rnn.train(mode)
        self.fc.train(mode)

    def eval(self):
        """设置评估模式"""
        self.rnn.eval()
        self.fc.eval()

    def parameters(self):
        """获取模型参数"""
        return list(self.rnn.parameters()) + list(self.fc.parameters())

    def state_dict(self):
        """获取模型状态"""
        return {'rnn': self.rnn.state_dict(), 'fc': self.fc.state_dict()}

    def load_state_dict(self, state_dict):
        """加载模型状态"""
        self.rnn.load_state_dict(state_dict['rnn'])
        self.fc.load_state_dict(state_dict['fc'])

    def get_config(self):
        """获取模型配置"""
        return {
            'model_type': 'rnn',
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
            'num_layers': self.num_layers,
            'bidirectional': self.bidirectional,
            'dropout': self.dropout
        }

    def update(self, data):
        """更新模型"""
        pass

    def to(self, device):
        """将模型移动到指定设备"""
        self.rnn.to(device)
        self.fc.to(device)
        return self


def _register_rnn():
    """注册 RNN 模型"""
    try:
        if ModelRegistry is None:
            raise ImportError("ModelRegistry 不可用")
        ModelRegistry.register_model(RNN, 'rnn')
    except Exception as e:
        _logger.debug("_register_rnn 执行失败: %s", e)
        import traceback; import logging
        get_logger("rnn").debug('skip: %s', traceback.format_exc()[-120:])
_register_rnn()
