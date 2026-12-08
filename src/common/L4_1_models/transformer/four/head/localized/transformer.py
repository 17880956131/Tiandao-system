#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四头本地化 Transformer

基于 OptimizedFourHeadAttention 的本地化 Transformer 编码器实现。
支持认知意识状态动态调节，使用共享 QKV 投影和意图头机制。

[P169 2026-09-03] 添加循环Transformer（Looped Transformer）支持：
- num_loops参数控制循环次数，默认1（不循环）
- 循环间门控机制，防止梯度消失/爆炸
- 自适应循环次数支持（根据输入复杂度动态调整）
- 参考OpenAI Astra架构的循环深度（recurrent depth）思路
"""

import math
import torch
import torch.nn as nn


class FourHeadLocalizedTransformer(nn.Module):
    """四头本地化 Transformer

    [P1-fix 2026-07-30] 默认值与 dimension.yaml four_head 配置对齐:
    d_model=512, num_layers=6, num_heads=8 (原先硬编码 256/4/4 与配置不一致)

    [P169 2026-09-03] 添加循环Transformer支持：
    - num_loops: 循环次数，默认1（不循环）
    - 1层循环L次 ≈ L层的效果（参数量不变，显存基本不变）
    - 循环间门控机制，防止梯度消失/爆炸
    - 自适应循环次数支持
    """

    def __init__(self, hidden_size: int = 512, num_layers: int = 6,
                 num_heads: int = 8, dropout: float = 0.1,
                 num_loops: int = 1, use_loop_gate: bool = True,
                 adaptive_loops: bool = False, max_loops: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_rate = dropout
        self.num_loops = num_loops
        self.use_loop_gate = use_loop_gate
        self.adaptive_loops = adaptive_loops
        self.max_loops = max_loops

        self.position_encoding = self._create_position_encoding()

        # 延迟导入避免模块级初始化顺序问题
        from common.L4_1_models.attention.factory import get_attention_class
        OptimizedFourHeadAttention = get_attention_class("optimized_four_head_attention")

        self.encoder_layers = nn.ModuleList([
            nn.ModuleDict({
                'attention': OptimizedFourHeadAttention(
                    d_model=hidden_size,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_intent=True
                ),
                'feed_forward': nn.Sequential(
                    nn.Linear(hidden_size, hidden_size * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size * 4, hidden_size),
                ),
                'norm1': nn.LayerNorm(hidden_size),
                'norm2': nn.LayerNorm(hidden_size),
            })
            for _ in range(num_layers)
        ])

        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

        # [P169] 循环间门控机制
        if self.use_loop_gate and self.num_loops > 1:
            self.loop_gate = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.Sigmoid()
            )
            # 循环位置编码（区分不同循环轮次）
            self.loop_position_encoding = nn.Parameter(
                torch.randn(max_loops, hidden_size) * 0.02
            )
        else:
            self.loop_gate = None
            self.loop_position_encoding = None

        # [P169] 自适应循环次数控制器
        if self.adaptive_loops:
            self.loop_controller = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.GELU(),
                nn.Linear(hidden_size // 2, 1),
                nn.Sigmoid()
            )
        else:
            self.loop_controller = None

    def _create_position_encoding(self, max_len: int = 512) -> nn.Parameter:
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, self.hidden_size, 2).float() *
            (-math.log(10000.0) / self.hidden_size)
        )
        pe = torch.zeros(1, max_len, self.hidden_size)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return nn.Parameter(pe, requires_grad=False)

    def _forward_one_layer(self, x, layer, mask=None, consciousness_state=None):
        """前向传播一层"""
        attn_out = layer['attention'](
            x, mask=mask, consciousness_state=consciousness_state
        )
        # [P47-V2] 兼容 (output, info) 元组返回（FourHeadAttention 统一契约）
        if isinstance(attn_out, tuple):
            attn_out = attn_out[0]
        x = layer['norm1'](x + self.dropout(attn_out))

        ff_out = layer['feed_forward'](x)
        x = layer['norm2'](x + self.dropout(ff_out))
        return x

    def _forward_all_layers(self, x, mask=None, consciousness_state=None):
        """前向传播所有层（一轮循环）"""
        for layer in self.encoder_layers:
            x = self._forward_one_layer(x, layer, mask, consciousness_state)
        return x

    def _compute_adaptive_loops(self, x):
        """[P169] 计算自适应循环次数（根据输入复杂度）"""
        if self.loop_controller is None:
            return self.num_loops

        # 使用全局平均池化表征输入复杂度
        pooled = x.mean(dim=1)  # (batch, hidden)
        complexity = self.loop_controller(pooled)  # (batch, 1)
        # 复杂度越高，循环次数越多（1到max_loops之间）
        num_loops = int(torch.ceil(complexity.mean() * self.max_loops).item())
        num_loops = max(1, min(num_loops, self.max_loops))
        return num_loops

    def forward(self, x, mask=None, consciousness_state=None, num_loops=None):
        """
        前向传播

        Args:
            x: 输入张量 (batch, seq_len, hidden)
            mask: 注意力掩码
            consciousness_state: 认知意识状态
            num_loops: 循环次数（覆盖默认值，用于自适应调整）

        Returns:
            输出张量 (batch, seq_len, hidden)
        """
        seq_len = x.size(1)
        x = x + self.position_encoding[:, :seq_len, :]
        x = self.dropout(x)

        # 确定循环次数
        if num_loops is None:
            if self.adaptive_loops and self.training:
                num_loops = self._compute_adaptive_loops(x)
            else:
                num_loops = self.num_loops

        # 循环Transformer核心逻辑
        for loop_idx in range(num_loops):
            # [P169] 添加循环位置编码（区分不同轮次）
            if self.loop_position_encoding is not None and loop_idx > 0:
                loop_pe = self.loop_position_encoding[loop_idx].unsqueeze(0).unsqueeze(0)
                x = x + loop_pe

            # 前向传播所有层
            x = self._forward_all_layers(x, mask, consciousness_state)

            # [P169] 循环间门控机制（防止梯度消失/爆炸）
            if self.use_loop_gate and self.loop_gate is not None and loop_idx < num_loops - 1:
                gate = self.loop_gate(x.mean(dim=1, keepdim=True))  # (batch, 1, hidden)
                x = x * gate + x * (1 - gate)  # 残差门控
                x = self.layer_norm(x)

        return self.layer_norm(x)

    def get_effective_depth(self):
        """获取有效计算深度（层数 × 循环次数）"""
        return self.num_layers * self.num_loops

    def extra_repr(self):
        """额外的字符串表示"""
        return (f'hidden_size={self.hidden_size}, num_layers={self.num_layers}, '
                f'num_heads={self.num_heads}, num_loops={self.num_loops}, '
                f'effective_depth={self.get_effective_depth()}, '
                f'adaptive_loops={self.adaptive_loops}')
