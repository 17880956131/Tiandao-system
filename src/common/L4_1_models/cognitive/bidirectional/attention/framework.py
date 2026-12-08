# -*- coding: utf-8 -*-
"""
双向注意力框架 - Bidirectional Attention Framework

提供双向注意力机制的核心实现，支持前向和后向注意力计算。
"""

import numpy as np
import logging
from typing import Dict

logger = logging.getLogger('BidirectionalAttention')


from common.L3_0_base import BaseModule
class BidirectionalAttention(BaseModule):
    """双向注意力机制

    [P444] 占位实现：numpy 双向注意力，未接入训练。
    虽被 liquid/variants/vertical.py import 并实例化两次，但：
      - unified_attention 实例化后从未被调用；
      - bidirectional_flow.forward 仅在 process() 的 `with torch.no_grad()` numpy
        推理路径中调用，且消费方显式 `isinstance(out, np.ndarray)` 判断——若返回非
        ndarray 即退化为 torch.randn 随机占位；
      - _forward/_backward/_output_weights 为 np.random.randn，类继承 BaseModule
        而非 nn.Module 子模块，不被 VerticalLiquidNeurons.parameters() 收集，不进任何
        optimizer。
    若强行注册 nn.Parameter 并改 torch.matmul，forward 将返回 Tensor，vertical.py
    的 isinstance 判断会落空而走随机退化分支，破坏现有行为且权重仍不进训练。故保持
    numpy 实现与返回类型不变，仅在此标注。
    """
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256):
        """
        初始化双向注意力
        
        Args:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 初始化注意力权重
        self._forward_weights = np.random.randn(input_dim, hidden_dim) * 0.01
        self._backward_weights = np.random.randn(input_dim, hidden_dim) * 0.01
        self._output_weights = np.random.randn(2 * hidden_dim, input_dim) * 0.01
        
        logger.info(f"双向注意力框架初始化: input_dim={input_dim}, hidden_dim={hidden_dim}")
    
    def forward_attention(self, inputs: np.ndarray) -> np.ndarray:
        """
        前向注意力计算
        
        Args:
            inputs: 输入数据 (batch_size, seq_len, input_dim)
        
        Returns:
            前向注意力输出
        """
        if len(inputs.shape) == 2:
            inputs = inputs[np.newaxis, ...]
        
        batch_size, seq_len, _ = inputs.shape
        outputs = np.zeros((batch_size, seq_len, self.hidden_dim))
        
        for i in range(seq_len):
            # 前向注意力：关注前面的信息
            context = np.mean(inputs[:, :i+1, :], axis=1)
            outputs[:, i, :] = self._apply_attention(inputs[:, i, :], context)
        
        return outputs.squeeze()
    
    def backward_attention(self, inputs: np.ndarray) -> np.ndarray:
        """
        后向注意力计算
        
        Args:
            inputs: 输入数据 (batch_size, seq_len, input_dim)
        
        Returns:
            后向注意力输出
        """
        if len(inputs.shape) == 2:
            inputs = inputs[np.newaxis, ...]
        
        batch_size, seq_len, _ = inputs.shape
        outputs = np.zeros((batch_size, seq_len, self.hidden_dim))
        
        for i in range(seq_len):
            # 后向注意力：关注后面的信息
            context = np.mean(inputs[:, i:, :], axis=1)
            outputs[:, i, :] = self._apply_attention(inputs[:, i, :], context)
        
        return outputs.squeeze()
    
    def _apply_attention(self, query: np.ndarray, context: np.ndarray) -> np.ndarray:
        """
        应用注意力机制
        
        Args:
            query: 查询向量
            context: 上下文向量
        
        Returns:
            注意力输出
        """
        # 计算注意力分数
        scores = np.dot(query, context.T)
        weights = self._softmax(scores)
        
        # 加权求和
        output = np.dot(weights, context)
        return output
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax函数"""
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum(axis=-1, keepdims=True)
    
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        双向注意力前向传播
        
        Args:
            inputs: 输入数据
        
        Returns:
            双向注意力融合输出
        """
        # 前向和后向注意力
        forward_out = self.forward_attention(inputs)
        backward_out = self.backward_attention(inputs)
        
        # 拼接双向输出
        combined = np.concatenate([forward_out, backward_out], axis=-1)
        
        # 投影到输出维度
        output = np.dot(combined, self._output_weights)
        
        return output
    
    def get_parameters(self) -> Dict[str, np.ndarray]:
        """获取模型参数"""
        return {
            'forward_weights': self._forward_weights,
            'backward_weights': self._backward_weights,
            'output_weights': self._output_weights,
        }
    
    def set_parameters(self, params: Dict[str, np.ndarray]):
        """设置模型参数"""
        if 'forward_weights' in params:
            self._forward_weights = params['forward_weights']
        if 'backward_weights' in params:
            self._backward_weights = params['backward_weights']
        if 'output_weights' in params:
            self._output_weights = params['output_weights']


class BidirectionalAttentionLayer(BaseModule):
    """双向注意力层"""
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256, num_layers: int = 1):
        """
        初始化双向注意力层
        
        Args:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            num_layers: 层数
        """
        self.layers = []
        for _ in range(num_layers):
            self.layers.append(BidirectionalAttention(input_dim, hidden_dim))
            input_dim = hidden_dim
        
        logger.info(f"双向注意力层初始化: {num_layers} 层")
    
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """前向传播"""
        x = inputs
        for layer in self.layers:
            x = layer.forward(x)
        return x


# 创建默认实例
_default_bidirectional_attention = None


def get_bidirectional_attention(input_dim: int = 128, hidden_dim: int = 256):
    """获取全局双向注意力实例"""
    global _default_bidirectional_attention
    if _default_bidirectional_attention is None:
        _default_bidirectional_attention = BidirectionalAttention(input_dim, hidden_dim)
    return _default_bidirectional_attention


def create_bidirectional_attention_layer(input_dim: int = 128, hidden_dim: int = 256, num_layers: int = 1):
    """创建双向注意力层"""
    return BidirectionalAttentionLayer(input_dim, hidden_dim, num_layers)
