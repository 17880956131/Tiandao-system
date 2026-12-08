#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
选择性状态空间模块
借鉴Mamba架构,实现动态记忆管理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SelectiveStateSpace(nn.Module):
    """
    选择性状态空间模型
    动态选择要记住/遗忘的信息
    """

    def __init__(self, d_model: int = 128, d_state: int = 16, d_conv: int = 4):
        """
        初始化选择性状态空间模型

        Args:
            d_model: 模型维度
            d_state: 状态维度
            d_conv: 卷积核大小
        """
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv

        # 输入投影
        self.x_proj = nn.Linear(d_model, d_state * 2 + d_conv, bias=False)

        # 状态更新投影
        self.dt_proj = nn.Linear(d_state, d_model, bias=True)

        # A参数 (状态矩阵)
        self.A_log = nn.Parameter(torch.randn(d_model, d_state))

        # B参数 (输入矩阵)
        self.B = nn.Parameter(torch.randn(d_model, d_state))

        # C参数 (输出矩阵)
        self.C = nn.Parameter(torch.randn(d_model, d_state))

        # D参数 (跳跃连接)
        self.D = nn.Parameter(torch.zeros(d_model))

        # 卷积核
        self.conv = nn.Conv1d(
            d_model, d_model,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_model
        )

        # 初始化
        self._init_parameters()

    def _init_parameters(self):
        """初始化参数"""
        # A矩阵初始化为负值(确保稳定性)
        nn.init.xavier_uniform_(self.A_log)
        self.A_log.data[:, :self.d_state // 2] *= -1.0

        # B和C初始化
        nn.init.xavier_uniform_(self.B)
        nn.init.xavier_uniform_(self.C)

        # D初始化 — 小随机值而非全零，确保SSM门控有初始贡献
        nn.init.normal_(self.D, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 [batch, seq_len, d_model]

        Returns:
            输出张量 [batch, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape

        # 卷积预处理
        x_conv = x.transpose(1, 2)  # [batch, d_model, seq_len]
        x_conv = self.conv(x_conv)[:, :, :seq_len]
        x_conv = x_conv.transpose(1, 2)  # [batch, seq_len, d_model]
        x_conv = F.silu(x_conv)

        # 计算门控参数
        # [batch, seq_len, d_state * 2 + d_conv]
        x_proj_out = self.x_proj(x_conv)

        # 分割门控参数
        if self.d_conv > 1:
            x_proj_out, conv_weights = x_proj_out.split(
                [self.d_state * 2, self.d_conv], dim=-1)
        else:
            x_proj_out = x_proj_out[:, :, :self.d_state * 2]

        # 分割为门和输入
        gate, input_proj = x_proj_out.chunk(
            2, dim=-1)  # [batch, seq_len, d_state]

        # 应用门控
        gate = F.softplus(gate)
        input_proj = F.silu(input_proj)

        # 注: A/dt 投影当前为预留参数，未参与下面"简化选择性更新"（见 forward 循环）。
        # 状态更新采用门控近似: h = gate·h + (1-gate)·input·B
        # 如需完整 Mamba 式离散化(A·h + B·x, dt 控速)，属后续建模专项。

        # 状态更新 (简化的选择性扫描)
        h = torch.zeros(batch_size, d_model, self.d_state,
                        device=x.device, dtype=x.dtype)

        outputs = []
        for t in range(seq_len):
            # 选择性更新:基于当前输入决定状态更新
            gate_t = gate[:, t, :]  # [batch, d_state]
            input_t = input_proj[:, t, :]  # [batch, d_state]

            # 状态更新: h = gate * h + (1-gate) * input * B
            # gate_t: [batch, d_state] -> [batch, 1, d_state] 以匹配 h: [batch, d_model, d_state]
            gate_t_expanded = gate_t.unsqueeze(1)  # [batch, 1, d_state]
            input_t_expanded = input_t.unsqueeze(1)  # [batch, 1, d_state]

            # B: [d_model, d_state] -> [1, d_model, d_state] 以便广播
            B_expanded = self.B.float().unsqueeze(0)  # [1, d_model, d_state]

            h = gate_t_expanded * h + \
                (1 - gate_t_expanded) * input_t_expanded * B_expanded

            # 输出计算: y = h @ C^T
            # h: [batch, d_model, d_state], C^T: [1, d_state, d_model] -> [batch, d_model, d_model]
            # 然后对d_model维度求和得到[batch, d_model]
            C_T = self.C.float().transpose(
                0, 1).unsqueeze(0)  # [1, d_state, d_model]
            y_t = torch.matmul(h, C_T)  # [batch, d_model, d_model]
            y_t = y_t.sum(dim=-1)  # [batch, d_model]
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # [batch, seq_len, d_model]

        # 确保维度匹配
        if y.shape != x_conv.shape:
            raise RuntimeError(
                f"Shape mismatch: y={y.shape}, x_conv={x_conv.shape}")

        # 跳跃连接: D是[d_model],x_conv是[batch, seq_len, d_model]
        y = y + (F.silu(self.D).unsqueeze(0).unsqueeze(0) * x_conv)

        return y

    class MultiScaleStateSpace(nn.Module):
        """
        多尺度状态空间模型
        在不同尺度上进行状态建模
        """

        def __init__(self, d_model: int = 128, d_state: int = 16, scales: list = None):
            """
            初始化多尺度状态空间模型

            Args:
                d_model: 模型维度
                d_state: 状态维度
                scales: 尺度列表
            """
            super().__init__()

            self.d_model = d_model
            self.d_state = d_state
            self.scales = scales or [1, 2, 4]

            # 不同尺度的SSM
            self.ssm_layers = nn.ModuleList([
                SelectiveStateSpace(d_model, d_state, d_conv=scale)
                for scale in self.scales
            ])

            # 尺度融合
            self.fusion = nn.Linear(d_model * len(self.scales), d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            前向传播

            Args:
                x: 输入张量 [batch, seq_len, d_model]

            Returns:
                输出张量 [batch, seq_len, d_model]
            """
            # 多尺度处理
            outputs = []
            for ssm in self.ssm_layers:
                outputs.append(ssm(x))

            # 拼接和融合
            combined = torch.cat(outputs, dim=-1)
            output = self.fusion(combined)

            return output

        class SelectiveCognitiveStateSpace(nn.Module):
            """
            认知状态空间模型
            结合选择性状态空间和认知注意力
            """

            def __init__(
                self,
                d_model: int,
                d_state: int = 16,
                n_heads: int = 4,
                dropout: float = 0.1
            ):
                """
                初始化认知状态空间模型

                Args:
                    d_model: 模型维度
                    d_state: 状态维度
                    n_heads: 注意力头数
                    dropout: Dropout概率
                """
                super().__init__()

                self.d_model = d_model
                self.d_state = d_state
                self.n_heads = n_heads

                # 状态空间模型
                self.ssm = SelectiveStateSpace(d_model, d_state)

                # 轻量级注意力
                from common.L4_1_models.transformer import get_transformer_class
                AttentionCls = get_transformer_class("enhanced_cognitive_attention_lightweight")
                self.attention = AttentionCls(
                    d_model=d_model,
                    n_heads=n_heads,
                    dropout=dropout
                )

                # 融合层
                self.fusion = nn.Linear(d_model * 2, d_model)
                self.norm = nn.LayerNorm(d_model)

                # Dropout
                self.dropout = nn.Dropout(dropout)

            def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
                """
                前向传播

                Args:
                    x: 输入张量 [batch, seq_len, d_model]
                    mask: 注意力掩码

                Returns:
                    输出张量 [batch, seq_len, d_model]
                """
                # 状态空间处理
                ssm_output = self.ssm(x)

                # 注意力处理
                attn_output = self.attention(x, mask)

                # 融合
                combined = torch.cat([ssm_output, attn_output], dim=-1)
                fused = self.fusion(combined)

                # 残差连接和归一化
                output = self.norm(x + self.dropout(fused))

                return output


def create_selective_state_space(d_model: int, d_state: int = 16) -> SelectiveStateSpace:
    """
    创建选择性状态空间模型

    Args:
        d_model: 模型维度
        d_state: 状态维度

    Returns:
        选择性状态空间模型
    """
    return SelectiveStateSpace(d_model, d_state)


def create_cognitive_state_space(
    d_model: int,
    d_state: int = 16,
    n_heads: int = 4,
    dropout: float = 0.1
) -> SelectiveStateSpace.MultiScaleStateSpace.SelectiveCognitiveStateSpace:
    """
    创建认知状态空间模型

    Args:
        d_model: 模型维度
        d_state: 状态维度
        n_heads: 注意力头数
        dropout: Dropout概率

    Returns:
        认知状态空间模型
    """
    return SelectiveStateSpace.MultiScaleStateSpace.SelectiveCognitiveStateSpace(
        d_model, d_state, n_heads, dropout
    )
