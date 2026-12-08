# -*- coding: utf-8 -*-
"""
注意力残差模型 CPU 版本 - Attention Residuals CPU

提供基于 NumPy 的注意力残差模型实现，不依赖 PyTorch。
"""

import numpy as np
import logging
from typing import Dict

logger = logging.getLogger('AttentionResidualsCPU')


from common.L3_0_base import BaseModule
class AttentionResidualModel(BaseModule):
    """注意力残差模型"""
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 1024, num_heads: int = 8):
        """
        初始化注意力残差模型
        
        Args:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            num_heads: 注意力头数量
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # 初始化权重参数
        self._init_weights()
        
        logger.info(f"注意力残差模型初始化: input_dim={input_dim}, hidden_dim={hidden_dim}, heads={num_heads}")
    
    def _init_weights(self):
        """初始化模型权重"""
        scale = 0.01
        
        # 查询、键、值投影权重
        self.W_q = np.random.randn(self.num_heads, self.input_dim, self.head_dim) * scale
        self.W_k = np.random.randn(self.num_heads, self.input_dim, self.head_dim) * scale
        self.W_v = np.random.randn(self.num_heads, self.input_dim, self.head_dim) * scale
        
        # 输出投影权重
        self.W_o = np.random.randn(self.num_heads * self.head_dim, self.input_dim) * scale
        
        # 残差连接权重
        self.W_res = np.random.randn(self.input_dim, self.input_dim) * scale
        
        # 层归一化参数
        self.gamma = np.ones(self.input_dim)
        self.beta = np.zeros(self.input_dim)
    
    def _layer_norm(self, x: np.ndarray) -> np.ndarray:
        """层归一化"""
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return self.gamma * (x - mean) / np.sqrt(var + 1e-6) + self.beta
    
    def _scaled_dot_product_attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        缩放点积注意力
        
        Args:
            q: 查询向量 (batch, heads, seq_len, head_dim)
            k: 键向量 (batch, heads, seq_len, head_dim)
            v: 值向量 (batch, heads, seq_len, head_dim)
        
        Returns:
            注意力输出
        """
        # 计算注意力分数
        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        
        # Softmax
        exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        # 加权求和
        output = np.matmul(attn_weights, v)
        return output
    
    def _multi_head_attention(self, x: np.ndarray) -> np.ndarray:
        """
        多头注意力
        
        Args:
            x: 输入数据 (batch, seq_len, input_dim)
        
        Returns:
            多头注意力输出
        """
        batch_size, seq_len, _ = x.shape
        
        # 投影到多个头
        q = np.einsum('bsd,hde->bhse', x, self.W_q)  # (batch, heads, seq_len, head_dim)
        k = np.einsum('bsd,hde->bhse', x, self.W_k)
        v = np.einsum('bsd,hde->bhse', x, self.W_v)
        
        # 计算注意力
        attn_out = self._scaled_dot_product_attention(q, k, v)
        
        # 拼接多头输出
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        
        # 输出投影
        output = np.matmul(attn_out, self.W_o)
        return output
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        前向传播
        
        Args:
            x: 输入数据 (batch, seq_len, input_dim) 或 (seq_len, input_dim)
        
        Returns:
            输出数据
        """
        if len(x.shape) == 2:
            x = x[np.newaxis, ...]
        
        # 多头注意力
        attn_out = self._multi_head_attention(x)
        
        # 残差连接 + 层归一化
        residual = x + np.matmul(attn_out, self.W_res)
        output = self._layer_norm(residual)
        
        return output.squeeze()
    
    def get_parameters(self) -> Dict[str, np.ndarray]:
        """获取模型参数"""
        return {
            'W_q': self.W_q,
            'W_k': self.W_k,
            'W_v': self.W_v,
            'W_o': self.W_o,
            'W_res': self.W_res,
            'gamma': self.gamma,
            'beta': self.beta,
        }
    
    def set_parameters(self, params: Dict[str, np.ndarray]):
        """设置模型参数"""
        if 'W_q' in params:
            self.W_q = params['W_q']
        if 'W_k' in params:
            self.W_k = params['W_k']
        if 'W_v' in params:
            self.W_v = params['W_v']
        if 'W_o' in params:
            self.W_o = params['W_o']
        if 'W_res' in params:
            self.W_res = params['W_res']
        if 'gamma' in params:
            self.gamma = params['gamma']
        if 'beta' in params:
            self.beta = params['beta']


def create_attn_res_model(input_dim: int = 512, hidden_dim: int = 1024, num_heads: int = 8) -> AttentionResidualModel:
    """
    创建注意力残差模型
    
    Args:
        input_dim: 输入维度
        hidden_dim: 隐藏层维度
        num_heads: 注意力头数量
    
    Returns:
        AttentionResidualModel: 注意力残差模型实例
    """
    return AttentionResidualModel(input_dim, hidden_dim, num_heads)


def create_default_attn_res_model() -> AttentionResidualModel:
    """创建默认的注意力残差模型"""
    return AttentionResidualModel()
