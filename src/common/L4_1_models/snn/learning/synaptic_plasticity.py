# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
突触可塑性控制器 (True PyTorch可微版) — SynapticPlasticityController

从手工 STDP 循环 → 真正的 nn.Parameter 权重 + autograd STDP
- 权重: nn.Parameter (可学习)
- STDP: 用 autograd 友好的向量化公式替代手工循环
- Hebbian: 真正的内积 + outer product
- 支持 .backward() 反向传播

修复历史:
  - 2026-07-23: 改造为 nn.Module，STDP 规则用向量化公式替换循环
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class SynapticPlasticityController(nn.Module):
    """突触可塑性控制器 (可训练)

    内部:
      - learn_rate: nn.Parameter (可学习学习率)
      - tau_plus, tau_minus: nn.Parameter (可学习时间常数)
      - weights: nn.Parameter (可学习突触权重)
    """

    def __init__(self,
                 learning_rate: float = 0.01,
                 n_pre: int = 100,
                 n_post: int = 100,
                 tau: float = 10.0):
        super().__init__()
        # 可学习学习率 (用 log_pars 避免负值)
        self.log_lr = nn.Parameter(torch.log(torch.tensor(learning_rate)))
        # 可学习时间常数
        self.log_tau = nn.Parameter(torch.log(torch.tensor(tau)))

        # 突触权重 (真正的 nn.Parameter)
        self.weights = nn.Parameter(
            torch.randn(n_pre, n_post) * 0.01
        )

        self.n_pre = n_pre
        self.n_post = n_post

    @property
    def learning_rate(self) -> torch.Tensor:
        return torch.exp(self.log_lr)

    @property
    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau)

    def stdp_step(self,
                  pre_spikes: torch.Tensor,
                  post_spikes: torch.Tensor) -> torch.Tensor:
        """向量化 STDP 规则 (真正可微)

        Args:
            pre_spikes: (B, n_pre, T) 或 (B, T, n_pre)  突触前脉冲
            post_spikes: (B, n_post, T) 或 (B, T, n_post) 突触后脉冲
        Returns:
            dw: (B, n_pre, n_post) 突触权重更新
        """
        # 自动检测并归一化为 (B, N, T) 格式
        # 假设较小维度是脉冲计数(典型 N <= 1000), T 维度通常 <= 10000
        pre_spikes = self._normalize_spike_shape(pre_spikes, self.n_pre)
        post_spikes = self._normalize_spike_shape(post_spikes, self.n_post)

        # 构造时间差矩阵 Δt = t_post - t_pre ∈ [-T+1, T-1]
        T = pre_spikes.shape[-1]
        device = pre_spikes.device
        t_indices = torch.arange(T, device=device, dtype=torch.float32)

        # 计算所有 (t_pre, t_post) 配对的 Δt
        dt = t_indices.unsqueeze(1) - t_indices.unsqueeze(0)  # (T, T)

        # STDP 窗口权重: A_plus * exp(-Δt/τ) if Δt>0 else -A_minus * exp(Δt/τ)
        A_plus = 1.0
        A_minus = 1.0
        tau = self.tau
        stdp_kernel = torch.where(
            dt > 0,
            A_plus * torch.exp(-dt / tau),
            -A_minus * torch.exp(dt / tau)
        )  # (T, T)

        # 计算 (pre_spike @ kernel @ post_spike^T) 的向量化内积
        # pre_spikes: (B, n_pre, T), post_spikes: (B, n_post, T)
        # 目标: dw[b, i, j] = Σ_{t1, t2} pre[b,i,t1] * kernel[t1,t2] * post[b,j,t2]
        pre_kernel = torch.einsum('bit,tk->bik', pre_spikes, stdp_kernel)
        # pre_kernel: (B, n_pre, T)
        dw = torch.einsum('bik,bjk->bij', pre_kernel, post_spikes)
        # dw: (B, n_pre, n_post)

        return self.learning_rate * dw

    def _normalize_spike_shape(self, spikes: torch.Tensor, n_neurons: int) -> torch.Tensor:
        """将 spikes 统一转为 (B, N, T) 格式

        如果传入是 (B, T, N) 则转置为 (B, N, T)
        """
        if spikes.dim() != 3:
            raise ValueError(f"spikes 必须是 3D 张量, 实际: {spikes.dim()}D, shape={spikes.shape}")
        B, dim1, dim2 = spikes.shape
        # 通过与预期 n_neurons 比对判断维度顺序
        if dim1 == n_neurons and dim2 != n_neurons:
            return spikes  # 已经是 (B, N, T)
        elif dim2 == n_neurons and dim1 != n_neurons:
            return spikes.transpose(1, 2).contiguous()  # (B, T, N) -> (B, N, T)
        # 启发式: 若 dim1 较小 (< dim2), 视为 (B, N, T),否则转置
        if dim1 <= dim2:
            return spikes
        return spikes.transpose(1, 2).contiguous()

    def hebbian_step(self,
                     pre_spikes: torch.Tensor,
                     post_spikes: torch.Tensor) -> torch.Tensor:
        """Hebbian 学习规则 (可微)

        Δw = lr * <pre> ⊗ <post>
        """
        pre_avg = pre_spikes.mean(dim=-1)  # (B, n_pre)
        post_avg = post_spikes.mean(dim=-1)  # (B, n_post)
        # 外积: (B, n_pre, n_post)
        return self.learning_rate * torch.einsum('bi,bj->bij', pre_avg, post_avg)

    def forward(self,
                pre_spikes: torch.Tensor,
                post_spikes: torch.Tensor,
                learning_rule: str = 'stdp') -> torch.Tensor:
        """计算权重更新

        Args:
            pre_spikes: (B, n_pre, T)  突触前脉冲
            post_spikes: (B, n_post, T) 突触后脉冲
            learning_rule: 'stdp' 或 'hebbian'
        Returns:
            new_weights: (B, n_pre, n_post) 或广播后 (n_pre, n_post)
        """
        if learning_rule == 'stdp':
            dw = self.stdp_step(pre_spikes, post_spikes)
        elif learning_rule == 'hebbian':
            dw = self.hebbian_step(pre_spikes, post_spikes)
        else:
            raise ValueError(f"Unknown learning rule: {learning_rule}")

        # dw: (B, n_pre, n_post), 加上 self.weights 扩展到 batch
        return self.weights.unsqueeze(0) + dw

    # === 兼容旧 API ===
    def update_weights(self,
                       synapse_weights: torch.Tensor,
                       pre_spikes: torch.Tensor,
                       post_spikes: torch.Tensor,
                       learning_rule: str = 'stdp') -> torch.Tensor:
        """兼容旧 API

        Args:
            synapse_weights: (B, n_pre, n_post) 兼容接口
            pre_spikes: (B, n_pre, T)
            post_spikes: (B, n_post, T)
        """
        # 使用内部 nn.Parameter 替换传入的 synapse_weights
        with torch.no_grad():
            if synapse_weights.shape != self.weights.shape:
                # 调整内部 weights 形状
                self.weights = nn.Parameter(synapse_weights.clone())
        return self.forward(pre_spikes, post_spikes, learning_rule)

    def _stdp_learning(self, weights, pre_spikes, post_spikes):
        """兼容旧 API"""
        return self.stdp_step(pre_spikes, post_spikes)

    def _hebbian_learning(self, weights, pre_spikes, post_spikes):
        """兼容旧 API"""
        return self.hebbian_step(pre_spikes, post_spikes)


STDPLearning = SynapticPlasticityController
