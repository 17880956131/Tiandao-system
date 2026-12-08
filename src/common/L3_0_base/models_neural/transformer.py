# -*- coding: utf-8 -*-
"""
Transformer模型
"""

import torch
import torch.nn as nn
import math
from typing import Dict, Any
from common.L3_0_base import IModel


import logging
_logger = logging.getLogger(__name__)
class PositionalEncoding(nn.Module):
    """
    位置编码
    """

    def __init__(self, d_model, max_seq_length):
        super().__init__()
        self.d_model = d_model

        # 创建位置编码矩阵
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(
            0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(
            0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 注册为缓冲区
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        """
        前向传播

        Args:
          x: 输入数据 [batch_size, seq_length, d_model]

        Returns:
          位置编码后的数据
        """
        seq_length = x.size(1)
        return x + self.pe[:, :seq_length]


class Transformer(IModel, nn.Module):
    """
    Transformer模型
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化Transformer模型

        Args:
          config: 模型配置
        """
        IModel.__init__(self)  # 先调用IModel的__init__
        nn.Module.__init__(self)  # 再调用nn.Module的__init__
        config = config or {}
        self.input_dim = config.get('input_dim', 128)
        self.d_model = config.get('d_model', 256)
        self.num_heads = config.get('num_heads', 4)
        self.num_encoder_layers = config.get('num_encoder_layers', 2)
        self.num_decoder_layers = config.get('num_decoder_layers', 2)
        self.dim_feedforward = config.get('dim_feedforward', 512)
        self.dropout = config.get('dropout', 0.1)
        self.max_seq_length = config.get('max_seq_length', 100)
        self.device = config.get('device', 'cpu')

        # 输入嵌入
        self.embedding = nn.Linear(self.input_dim, self.d_model)

        # 位置编码
        self.positional_encoding = PositionalEncoding(
            self.d_model, self.max_seq_length)

        # Transformer
        self.transformer = nn.Transformer(
            d_model=self.d_model,
            nhead=self.num_heads,
            num_encoder_layers=self.num_encoder_layers,
            num_decoder_layers=self.num_decoder_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout
        )

        # 输出层
        self.fc = nn.Linear(self.d_model, self.input_dim)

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
            src = input_data
            tgt = input_data
        else:
            src = torch.FloatTensor(input_data)
            tgt = torch.FloatTensor(input_data)

        if src.dim() == 1:
            src = src.unsqueeze(0).unsqueeze(0)
            tgt = tgt.unsqueeze(0).unsqueeze(0)
        elif src.dim() == 2:
            src = src.unsqueeze(0)
            tgt = tgt.unsqueeze(0)

        with torch.no_grad():
            output = self.forward(src, tgt)
        return output.squeeze().numpy()

    def get_status(self) -> Dict[str, Any]:
        """获取模型状态"""
        return {
            'initialized': self._initialized,
            'model_type': 'transformer',
            'input_dim': self.input_dim,
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'num_encoder_layers': self.num_encoder_layers,
            'num_decoder_layers': self.num_decoder_layers,
            'device': self.device,
            'parameters': sum(p.numel() for p in self.parameters())
        }

    def shutdown(self) -> bool:
        """关闭模型"""
        self._initialized = False
        return True

    def forward(self, src, tgt):
        """
        前向传播

        Args:
          src: 源序列 [batch_size, src_seq_length, input_dim]
          tgt: 目标序列 [batch_size, tgt_seq_length, input_dim]

        Returns:
          模型输出 [batch_size, tgt_seq_length, input_dim]
        """
        # 嵌入
        src_emb = self.embedding(src)
        tgt_emb = self.embedding(tgt)

        # 位置编码
        src_emb = self.positional_encoding(src_emb)
        tgt_emb = self.positional_encoding(tgt_emb)

        # 转换为Transformer期望的形状 [seq_length, batch_size, d_model]
        src_emb = src_emb.permute(1, 0, 2)
        tgt_emb = tgt_emb.permute(1, 0, 2)

        # 生成掩码
        src.size(1)
        tgt_seq_length = tgt.size(1)

        # 源序列掩码
        src_mask = None

        # 目标序列掩码
        tgt_mask = self.transformer.generate_square_subsequent_mask(
            tgt_seq_length)

        # 内存掩码
        memory_mask = None

        # 前向传播
        output = self.transformer(
            src_emb,
            tgt_emb,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask
        )

        # 转换回 [batch_size, seq_length, d_model]
        output = output.permute(1, 0, 2)

        # 输出层
        output = self.fc(output)

        return output

    def train(self, mode=True):
        """
        设置模型为训练模式

        Args:
          mode: 是否为训练模式
        """
        self.embedding.train(mode)
        self.positional_encoding.train(mode)
        self.transformer.train(mode)
        self.fc.train(mode)

    def eval(self):
        """
        设置模型为评估模式
        """
        self.embedding.eval()
        self.positional_encoding.eval()
        self.transformer.eval()
        self.fc.eval()

    def parameters(self):
        """
        获取模型参数

        Returns:
          模型参数
        """
        return list(self.embedding.parameters()) + \
            list(self.transformer.parameters()) + \
            list(self.fc.parameters())

    def state_dict(self):
        """
        获取模型状态

        Returns:
          模型状态字典
        """
        return {
            'embedding': self.embedding.state_dict(),
            'transformer': self.transformer.state_dict(),
            'fc': self.fc.state_dict()
        }

    def load_state_dict(self, state_dict):
        """
        加载模型状态

        Args:
          state_dict: 模型状态字典
        """
        self.embedding.load_state_dict(state_dict['embedding'])
        self.transformer.load_state_dict(state_dict['transformer'])
        self.fc.load_state_dict(state_dict['fc'])

    def get_config(self):
        """
        获取模型配置

        Returns:
          模型配置字典
        """
        return {
            'model_type': 'transformer',
            'input_dim': self.input_dim,
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'num_encoder_layers': self.num_encoder_layers,
            'num_decoder_layers': self.num_decoder_layers,
            'dim_feedforward': self.dim_feedforward,
            'dropout': self.dropout,
            'max_seq_length': self.max_seq_length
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
        self.embedding.to(device)
        self.positional_encoding.to(device)
        self.transformer.to(device)
        self.fc.to(device)
        return self


def _register():
    try:
        from common.L5_0_core.model_management import register_model
        register_model('transformer', Transformer)
    except ImportError as e:
        _logger.debug("_register 操作失败: %s", e)

_register()
