# -*- coding: utf-8 -*-
"""混合专家模型模块 - Mixture of Experts

[P1-fix 2026-07-30] 修复桩实现：添加真正 router/gate 网络 + top_k 稀疏激活
+ 负载均衡损失。参考 colibri 路由算法 (sigmoid → bias-augmented top-K)。

设计原则:
- 能者上庸者下: router 评分 → top_k 选择 → 未选中专家不参与计算
- 负载均衡: aux_loss 防止所有 token 都路由到同一专家
- 可选噪声: 训练时注入噪声促进探索
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """单个专家网络"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class MixtureOfExperts(nn.Module):
    """混合专家模型 — 稀疏激活版

    Args:
        input_dim: 输入维度
        hidden_dim: 专家隐藏层维度
        output_dim: 输出维度
        num_experts: 专家数量
        top_k: 每个 token 选择的专家数
        router_bias: 路由偏置 (可学习), 类似 colibri 的 bias-augmented top-K
        noise_std: 训练时路由噪声标准差 (0=无噪声)
        aux_loss_weight: 负载均衡损失权重
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_experts: int = 4, top_k: int = 2,
                 router_bias: bool = True, noise_std: float = 0.0,
                 aux_loss_weight: float = 0.01):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.noise_std = noise_std
        self.aux_loss_weight = aux_loss_weight

        # 专家网络
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, output_dim)
            for _ in range(num_experts)
        ])

        # 路由器 (Gate Network) — 核心修复
        self.router = nn.Linear(input_dim, num_experts)
        self.router_bias = nn.Parameter(torch.zeros(num_experts)) if router_bias else None

        # 初始化 router (小权重, 避免初始阶段偏向某个专家)
        nn.init.xavier_uniform_(self.router.weight, gain=0.1)
        nn.init.zeros_(self.router.bias)

        # 缓存最近一次的路由统计 (用于调试和负载监控)
        self._last_router_probs = None
        self._last_expert_counts = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        稀疏 MoE 前向传播

        Args:
            x: [batch_size, seq_len, input_dim] 或 [batch_size, input_dim] 或 [input_dim]

        Returns:
            output: [batch_size, seq_len, output_dim] 或 [batch_size, output_dim]
                    若输入为 1D [input_dim]，则输出 [output_dim]
        """
        # [P587] 1D 输入（统一图喂入单个状态向量 [input_dim]）→ 当作 batch=1 处理，
        # 否则 router 输出为 1D，后续 top_k_indices[:, k] 索引越界。
        _squeezed = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            _squeezed = True

        orig_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, d = x.shape
            x_flat = x.view(-1, d)  # [B*S, d]
        else:
            x_flat = x  # [B, d]

        n_tokens = x_flat.size(0)

        # 1. 路由打分: sigmoid(x · W_e + bias)
        router_logits = self.router(x_flat)  # [N, num_experts]
        if self.router_bias is not None:
            router_logits = router_logits + self.router_bias

        # 训练时注入噪声促进探索
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(router_logits) * self.noise_std
            router_logits = router_logits + noise

        router_probs = torch.sigmoid(router_logits)  # [N, num_experts]
        # bias-augmented choice (参考 colibri)
        choice = router_probs + (self.router_bias if self.router_bias is not None else 0)

        # 2. top-K 选择
        top_k_weights, top_k_indices = torch.topk(choice, self.top_k, dim=-1)  # [N, K]

        # 3. 归一化路由权重
        top_k_weights = F.softmax(top_k_weights, dim=-1)  # [N, K]

        # 4. 稀疏计算: 只计算被选中的专家
        output = torch.zeros(n_tokens, self.experts[0].fc2.out_features,
                             device=x.device, dtype=x.dtype)

        for k in range(self.top_k):
            expert_idx = top_k_indices[:, k]  # [N] 每个 token 的第 k 个专家
            weight = top_k_weights[:, k]      # [N] 对应权重

            for e in range(self.num_experts):
                mask = (expert_idx == e)  # [N] 哪些 token 选了专家 e
                if not mask.any():
                    continue
                expert_input = x_flat[mask]  # [M, d]
                expert_output = self.experts[e](expert_input)  # [M, out_dim]
                output[mask] += weight[mask].unsqueeze(-1) * expert_output

        # 5. 负载均衡损失 (缓存, 由外部训练循环获取)
        # 鼓励专家被均匀使用: aux_loss = CV² (变异系数平方)
        with torch.no_grad():
            expert_counts = torch.zeros(self.num_experts, device=x.device)
            for k in range(self.top_k):
                for e in range(self.num_experts):
                    expert_counts[e] += (top_k_indices[:, k] == e).sum().float()
            self._last_expert_counts = expert_counts
            self._last_router_probs = router_probs.mean(dim=0)

        # 负载均衡 aux_loss
        if self.training:
            mean_load = expert_counts.mean()
            std_load = expert_counts.std()
            cv_squared = (std_load / (mean_load + 1e-8)) ** 2
            self._aux_loss = cv_squared * self.aux_loss_weight
        else:
            self._aux_loss = torch.tensor(0.0, device=x.device)

        # 恢复原始形状
        if len(orig_shape) == 3:
            output = output.view(orig_shape[0], orig_shape[1], -1)
        # [P587] 1D 输入 → 去掉 batch 维，输出 [output_dim]
        if _squeezed:
            output = output.squeeze(0)

        return output

    @property
    def aux_loss(self) -> torch.Tensor:
        """返回负载均衡损失, 供训练循环加入总损失"""
        return getattr(self, '_aux_loss', torch.tensor(0.0))

    def get_routing_stats(self) -> dict:
        """返回路由统计信息 (用于调试和监控)"""
        return {
            'router_probs': self._last_router_probs.tolist() if self._last_router_probs is not None else None,
            'expert_counts': self._last_expert_counts.tolist() if self._last_expert_counts is not None else None,
            'num_experts': self.num_experts,
            'top_k': self.top_k,
        }
