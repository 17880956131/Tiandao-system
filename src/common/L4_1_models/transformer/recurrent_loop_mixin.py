# -*- coding: utf-8 -*-
"""
通用循环机制Mixin - 可应用于任何序列模型

[P169] 循环Transformer架构的通用实现
参考OpenAI Astra架构的"循环深度"（recurrent depth）思路

核心思想：
- 同一组层反复循环使用，隐藏状态送回起点继续加工
- k层循环L次 ≈ k×L层效果，参数量不变、显存基本不变
- 拿时间换空间，特别适合资源有限的设备

使用方式：
    class MyModel(RecurrentLoopMixin, nn.Module):
        def __init__(self, num_loops=4, **kwargs):
            super().__init__(num_loops=num_loops, **kwargs)
            # 初始化你的层
        
        def forward_layers(self, x, **kwargs):
            # 实现你的层前向传播
            for layer in self.layers:
                x = layer(x, **kwargs)
            return x
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Dict, Any


class RecurrentLoopMixin:
    """通用循环机制Mixin
    
    可应用于任何序列模型（Transformer、CNN、RNN等）
    通过循环使用同一组层来提高有效计算深度，不增加参数量
    """
    
    def _init_recurrent_loop(
        self,
        num_loops: int = 1,
        use_loop_gate: bool = True,
        d_model: Optional[int] = None,
        adaptive_loops: bool = False,
        max_loops: int = 8,
    ):
        """初始化循环机制
        
        Args:
            num_loops: 循环次数，默认1（不循环）
            use_loop_gate: 是否使用循环间门控机制
            d_model: 模型维度，用于创建门控和位置编码
            adaptive_loops: 是否使用自适应循环次数
            max_loops: 最大循环次数
        """
        self.num_loops = num_loops
        self.use_loop_gate = use_loop_gate
        self.adaptive_loops = adaptive_loops
        self.max_loops = max_loops
        
        # 循环间门控机制（只有num_loops>1时才创建）
        if num_loops > 1 and use_loop_gate and d_model is not None:
            self.loop_gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Sigmoid()
            )
            # 循环位置编码（区分不同轮次）
            self.loop_position_encoding = nn.Parameter(
                torch.randn(num_loops, d_model) * 0.02
            )
            # 单独的循环归一化层
            self.loop_norm = nn.LayerNorm(d_model)
        else:
            self.loop_gate = None
            self.loop_position_encoding = None
            self.loop_norm = None
        
        # 自适应循环控制器
        if adaptive_loops and d_model is not None:
            self.loop_controller = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, 1),
                nn.Sigmoid()
            )
        else:
            self.loop_controller = None
    
    def get_effective_depth(self, num_layers: int) -> int:
        """获取有效计算深度
        
        Args:
            num_layers: 实际层数
            
        Returns:
            有效计算深度 = num_layers * num_loops
        """
        return num_layers * self.num_loops
    
    def forward_with_loops(
        self,
        x: torch.Tensor,
        forward_fn,
        **kwargs
    ) -> torch.Tensor:
        """使用循环机制执行前向传播
        
        Args:
            x: 输入张量
            forward_fn: 层前向传播函数，签名为 forward_fn(x, **kwargs) -> x
            **kwargs: 传递给forward_fn的其他参数
            
        Returns:
            循环后的输出张量
        """
        # 不循环的情况
        if self.num_loops <= 1:
            return forward_fn(x, **kwargs)
        
        # 循环执行
        for loop_idx in range(self.num_loops):
            # 添加循环位置编码（区分不同轮次）
            if self.loop_position_encoding is not None and loop_idx > 0:
                loop_pe = self.loop_position_encoding[loop_idx].unsqueeze(0).unsqueeze(0)
                x = x + loop_pe
            
            # 前向传播所有层
            x = forward_fn(x, **kwargs)
            
            # 循环间门控机制（防止梯度消失/爆炸）
            if self.loop_gate is not None and loop_idx < self.num_loops - 1:
                gate = self.loop_gate(x.mean(dim=1, keepdim=True))
                x = self.loop_norm(x + gate * x)
        
        return x
    
    def get_loop_config(self) -> Dict[str, Any]:
        """获取循环机制配置"""
        return {
            'num_loops': self.num_loops,
            'use_loop_gate': self.use_loop_gate,
            'adaptive_loops': self.adaptive_loops,
            'max_loops': self.max_loops,
            'has_loop_gate': self.loop_gate is not None,
            'has_loop_position_encoding': self.loop_position_encoding is not None,
        }


def create_recurrent_model(
    base_model_class,
    num_loops: int = 4,
    use_loop_gate: bool = True,
    **model_kwargs
):
    """创建带循环机制的模型（工厂函数）
    
    Args:
        base_model_class: 基础模型类
        num_loops: 循环次数
        use_loop_gate: 是否使用循环间门控
        **model_kwargs: 传递给基础模型的参数
        
    Returns:
        带循环机制的模型实例
    """
    # 动态创建带循环机制的模型类
    class RecurrentModel(RecurrentLoopMixin, base_model_class):
        def __init__(self, **kwargs):
            base_model_class.__init__(self, **kwargs)
            d_model = kwargs.get('d_model', None)
            self._init_recurrent_loop(
                num_loops=num_loops,
                use_loop_gate=use_loop_gate,
                d_model=d_model,
            )
    
    return RecurrentModel(**model_kwargs)
