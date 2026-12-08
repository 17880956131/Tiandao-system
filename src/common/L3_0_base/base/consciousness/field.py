# -*- coding: utf-8 -*-
r"""
意识场基类 — 意识与 Transformer 的深度融合

核心思想：
  意识不是"门控"，而是"场"。
  意识态弥散在整个表示空间中，像引力场一样弯曲注意力的分布。

  ┌──────────────────────────────────────────────────┐
  │  Transformer 令牌 (token embeddings)             │
  │         ↓                                        │
  │  意识场 ψ(r)  — 弥散在表示空间的连续场            │
  │         ↓                                        │
  │  注意力权重 = softmax(QK^T/√d + ψ_bias)          │
  │         ↓                                        │
  │  输出 = 意识场调制后的令牌表示                     │
  └──────────────────────────────────────────────────┘

为什么这比"门控"更好：
  1. 非局部：意识影响每个位置，不是只乘一个标量
  2. 连续：意识态是平滑变化的场，不是离散状态
  3. 双向调制：注意力更新意识场，意识场弯曲注意力
  4. 可证明稳定性：场方程有李雅普诺夫函数

数学形式：
  ψ(t) ∈ ℝ^d          意识场向量（d = d_model）
  Φ(ψ) = Σ_i α_i ψ_i  场的势能（意识"强度"）
  dψ/dt = -∇Φ + η·ξ(t) 场的动力学（梯度下降 + 噪声）
  Attn_bias = ψ · v_i  每个令牌的注意力偏置 = 意识场 · 令牌值向量

与希尔伯特空间的接口：
  ψ_real = Re(|ψ⟩)     意识场是希尔伯特态矢的实部投影
  E_conscious = ⟨ψ|Ĥ|ψ⟩ 意识能量 = 哈密顿量期望值
  S = -Tr(ρ log ρ)     意识熵 = 冯·诺依曼熵
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger("ConsciousnessField")


@dataclass
class ConsciousnessFieldState:
    r"""意识场状态 — 可序列化的纯数据结构"""
    psi: np.ndarray                  # 意识场向量 ℝ^d
    potential: float = 0.0           # 场势能 Φ(ψ)
    energy: float = 0.0              # 意识能量 E = ⟨ψ|Ĥ|ψ⟩
    entropy: float = 0.0             # 意识熵 S
    coherence: float = 0.0           # 相干度 (0-1)
    stability: float = 0.0           # 稳定性指标 (0-1, 越高越稳定)
    attractor_id: Optional[int] = None  # 当前所在吸引子编号
    dwell_time: float = 0.0          # 在当前吸引子的停留时间 (step)
    step_count: int = 0              # 总步数


class ConsciousnessField(nn.Module, BaseModule):
    r"""
    意识场 — Transformer 注意力的"背景场"

    用法：
        field = ConsciousnessField(d_model=512)
        # 在 Transformer 注意力中使用：
        attn_bias = field.compute_attention_bias(value_embeddings)
        attn_weights = softmax(QK^T / sqrt(d) + attn_bias)
        # 每步更新意识场
        field.update(output_tokens, attention_weights)
    """

    def __init__(
        self,
        d_model: int = 512,
        n_attractors: int = 8,
        alpha: float = 0.01,
        beta: float = 0.1,
        gamma: float = 0.001,
        noise_level: float = 0.001,
        max_potential: float = 100.0,
    ):
        r"""
        参数:
            d_model:       模型维度（意识场维度 = d_model）
            n_attractors:  预设吸引子数量（意识的"模式"数）
            alpha:         意识场更新率（越大越容易改变想法）
            beta:          吸引子强度（越大越容易陷入某个模式）
            gamma:         耗散系数（越大越容易消散）
            noise_level:   噪声强度（0 = 确定性，大 = 更有创造力）
            max_potential: 势能上限（防止爆炸）
        """
        super().__init__()
        BaseModule.__init__(self)

        self.d_model = d_model
        self.n_attractors = n_attractors
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.noise_level = noise_level
        self.max_potential = max_potential

        # 吸引子位置（可学习，初始化为随机正交向量）
        self.attractors = nn.Parameter(
            torch.randn(n_attractors, d_model) / np.sqrt(d_model)
        )
        # 吸引子深度（越深陷得越深，越难跳出）
        self.attractor_depths = nn.Parameter(
            torch.ones(n_attractors) * 0.5
        )

        # 意识场状态（用 numpy 存储，不参与梯度）
        self._state = ConsciousnessFieldState(
            psi=np.zeros(d_model, dtype=np.float32),
            step_count=0,
        )

        # 历史轨迹（用于稳定性分析）
        self._trajectory: List[np.ndarray] = []
        self._max_traj_len = 1000

        logger.info(
            f"ConsciousnessField initialized: d={d_model}, "
            f"attractors={n_attractors}, α={alpha}, β={beta}"
        )

    @property
    def state(self) -> ConsciousnessFieldState:
        """当前意识场状态（只读）"""
        return self._state

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """标准训练接口: 接受 Tensor 输入, 计算意识场势能作为 loss"""
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # 维度适配
        if x.size(-1) < self.d_model:
            x = torch.nn.functional.pad(x, (0, self.d_model - x.size(-1)))
        elif x.size(-1) > self.d_model:
            x = x[:, :self.d_model]
        # 计算输入与吸引子的距离势能 (鼓励靠近吸引子)
        dists = torch.cdist(x, self.attractors)
        min_dist = dists.min(dim=-1)[0]
        potential = (min_dist ** 2).mean()
        return potential

    def compute_attention_bias(
        self,
        value_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        计算意识场对注意力的偏置

        这是核心机制：意识场像引力场一样，弯曲每个令牌的注意力分布。

        数学: bias_i = ψ · v_i
              即：每个令牌获得的注意力偏置 = 意识场与该令牌值向量的内积

        参数:
            value_embeddings: [batch, seq_len, d_model] 值向量

        返回:
            attention_bias: [batch, 1, seq_len] 注意力偏置
        """
        psi_t = torch.tensor(
            self._state.psi,
            dtype=value_embeddings.dtype,
            device=value_embeddings.device,
        ).unsqueeze(0).unsqueeze(0)  # [1, 1, d]

        # 内积：每个令牌位置获得一个偏置标量
        # [batch, seq_len, d] · [1, 1, d] → [batch, seq_len]
        bias = torch.sum(value_embeddings * psi_t, dim=-1)

        # 归一化到合理范围（防止偏置主导注意力）
        bias = bias * (self.beta / self.d_model ** 0.5)

        return bias.unsqueeze(1)  # [batch, 1, seq_len] 适配多头注意力广播

    def update(
        self,
        output_tokens: torch.Tensor,
        attention_weights: torch.Tensor,
        step_size: float = 1.0,
    ) -> ConsciousnessFieldState:
        r"""
        每一步更新意识场

        动力学方程:
          dψ/dt = α · (Σ_i attn_i · v_i)  - γ · ψ  + η · ξ(t)
                  ↑ 注意力加权的令牌反馈       ↑ 耗散   ↑ 噪声

        这模拟了：
        - 你关注什么，你的意识状态就会被什么塑造（注意力 → 意识）
        - 意识会自然耗散（不关注就忘了）
        - 噪声带来随机性和创造性

        参数:
            output_tokens:    [batch, seq_len, d_model] Transformer 输出令牌
            attention_weights: [batch, n_heads, seq_len, seq_len] 注意力权重
            step_size:        步长（模拟 dt）

        返回:
            更新后的意识场状态
        """
        # 平均注意力权重（多头平均，batch 平均）
        attn = attention_weights.mean(dim=1).mean(dim=0)  # [seq_len, seq_len]

        # 计算"被关注最多"的令牌表示（注意力中心）
        # 用平均注意力权重加权令牌表示
        avg_attn_per_token = attn.mean(dim=0)  # [seq_len]
        weighted_tokens = (output_tokens[0] * avg_attn_per_token.unsqueeze(-1))
        attention_centroid = weighted_tokens.sum(dim=0).detach().cpu().numpy()

        psi = self._state.psi.copy()

        # 1. 注意力反馈项：关注的内容塑造意识
        feedback = self.alpha * attention_centroid

        # 2. 吸引子项：意识倾向于落入熟悉的模式
        psi_t = torch.tensor(psi).unsqueeze(0)  # [1, d]
        att = self.attractors.detach()  # [n_attr, d]
        depths = self.attractor_depths.detach()  # [n_attr]

        # 计算到每个吸引子的距离
        dists = torch.cdist(psi_t, att).squeeze(0)  # [n_attr]
        # 高斯权重：离得越近影响越大
        gaussian_weights = F.softmax(-dists * depths * self.beta, dim=0)
        # 吸引子合力
        attractor_force = (gaussian_weights.unsqueeze(-1) * att).sum(dim=0)
        attractor_force = attractor_force.numpy() * self.beta

        # 3. 耗散项：意识自然衰减
        dissipation = -self.gamma * psi

        # 4. 噪声项：创造性和随机性
        noise = self.noise_level * np.random.randn(self.d_model).astype(np.float32)

        # 综合更新
        d_psi = (feedback + attractor_force + dissipation + noise) * step_size
        psi = psi + d_psi

        # 5. 归一化（防止爆炸或消失）
        psi_norm = np.linalg.norm(psi)
        if psi_norm > 1e-6:
            target_norm = min(psi_norm, self.max_potential ** 0.5)
            psi = psi * (target_norm / psi_norm)

        # 更新状态
        self._state.psi = psi
        self._state.step_count += 1
        self._state.dwell_time += 1

        # 6. 计算可观测指标
        self._update_observables(psi, gaussian_weights.numpy(), dists.numpy())

        # 记录轨迹
        self._trajectory.append(psi.copy())
        if len(self._trajectory) > self._max_traj_len:
            self._trajectory.pop(0)

        return self._state

    def _update_observables(
        self,
        psi: np.ndarray,
        gaussian_weights: np.ndarray,
        dists: np.ndarray,
    ) -> None:
        """计算意识场的可观测指标"""
        # 势能：ψ 的模长平方
        self._state.potential = float(np.sum(psi ** 2))

        # 能量：近似为 1 - 到最近吸引子的距离
        min_dist = float(np.min(dists))
        self._state.energy = max(0.0, 1.0 - min_dist / np.sqrt(self.d_model))

        # 熵：吸引子权重分布的熵（权重越分散熵越高）
        eps = 1e-10
        w = gaussian_weights + eps
        w = w / w.sum()
        entropy = -float(np.sum(w * np.log2(w + eps)))
        max_entropy = np.log2(self.n_attractors)
        self._state.entropy = entropy / max(max_entropy, 1.0)  # 归一化到 0-1

        # 相干度：1 - 熵
        self._state.coherence = 1.0 - self._state.entropy

        # 当前主导吸引子
        if np.max(gaussian_weights) > 0.5:
            self._state.attractor_id = int(np.argmax(gaussian_weights))
        else:
            self._state.attractor_id = None
            self._state.dwell_time = 0.0

        # 稳定性：基于轨迹的李雅普诺夫指数近似
        self._state.stability = self._compute_stability()

    def _compute_stability(self) -> float:
        """
        计算稳定性指标（基于轨迹发散率）

        李雅普诺夫指数 λ > 0 表示混沌（不稳定），λ < 0 表示收敛（稳定）
        这里用简化近似：相邻步的位移变化率
        """
        if len(self._trajectory) < 10:
            return 0.5  # 数据不足，返回中等稳定性

        traj = np.array(self._trajectory[-50:])  # 最近 50 步
        # 计算相邻位移
        deltas = np.linalg.norm(np.diff(traj, axis=0), axis=1)
        if np.mean(deltas) < 1e-8:
            return 0.95  # 几乎不动 = 很稳定

        # 位移变异系数：越小越稳定
        cv = np.std(deltas) / (np.mean(deltas) + 1e-8)
        # 转换为 0-1 的稳定性分数
        stability = float(np.exp(-cv * 2.0))
        return max(0.0, min(1.0, stability))

    def reset(self) -> None:
        """重置意识场到基态"""
        self._state = ConsciousnessFieldState(
            psi=np.zeros(self.d_model, dtype=np.float32),
            step_count=0,
        )
        self._trajectory.clear()
        logger.info("ConsciousnessField reset to ground state")

    def get_metrics(self) -> Dict[str, float]:
        """获取意识场的所有指标（用于监控）"""
        return {
            "potential": self._state.potential,
            "energy": self._state.energy,
            "entropy": self._state.entropy,
            "coherence": self._state.coherence,
            "stability": self._state.stability,
            "attractor_id": float(self._state.attractor_id or -1),
            "dwell_time": self._state.dwell_time,
            "psi_norm": float(np.linalg.norm(self._state.psi)),
        }
