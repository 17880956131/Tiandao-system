# -*- coding: utf-8 -*-
"""
spatial_gradient_attention — 空间注意力梯度（信息源远近高低 → 注意力强弱自适应）

机制：把"环境空间信息源的远近/高低"映射为注意力权重分布，
      近距/高层信息源获得更高权重，远距/低层逐级衰减（可学习梯度）。

核心组件：
  1. 位置感知编码：输入特征携带空间坐标 pos（B, seq_len, D），
     — 远近（前 D-1 维欧氏距离）+ 高低（最后一维高度差）。
  2. 距离衰减梯度：decay = exp(-|alpha| * distance^2)，alpha 可学习（每头）
     — 近距强、远距弱（空间先验，参数自适应）。
  3. 高度层级权重：height = sigmoid(beta * pos_j_h)，beta 可学习
     — 高层语义信息源更受关注（j 为被关注源高度）。
  4. 空间偏差注入 QK：attn = softmax(QK^T/√d + gamma*decay*height)
     — 空间感知注意力权重。
  5. 内容-空间门控：gate = sigmoid(W·[content, spatial])
     — 动态平衡，规避"近而无关"（空间先验与内容语义冲突）。

自监督训练（无标签环境，符合统一训练图）：
  - 空间注意力重建损失（注意力输出 ≈ 输入）。
  - 空间选择先验（注意力偏向近距/高层信息源，alpha/beta 反向提供梯度）。
  - 衰减参数正则（防极端，保持梯度活跃）。

合规（P145/P373/P0-2）：
  - 继承 BaseTrainableComponent，train_step → TrainStepResult（loss 带 grad_fn）。
  - 标准 batch 键名，缺失安全降级；跨步状态 .detach()；动态层注册到 self。
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    ComponentTrainConfig,
)
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("SpatialGradientAttention")


class SpatialGradientAttention(BaseTrainableComponent):
    """空间注意力梯度 — 注意力脑区组件（远近高低自适应）"""

    def __init__(
        self,
        input_dim: int = 256,
        d_model: int = 512,
        num_heads: int = 4,
        spatial_dim: int = 3,
        alpha_init: float = 1.0,
        beta_init: float = 1.0,
        spatial_gamma: float = 1.0,
    ):
        super().__init__()
        if input_dim <= 0 or d_model <= 0 or num_heads <= 0:
            raise ValueError("input_dim/d_model/num_heads 必须为正整数")
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = max(1, d_model // num_heads)
        self.spatial_dim = spatial_dim
        self.spatial_gamma = float(spatial_gamma)

        # 输入投影（多模态特征 → d_model）
        self.input_proj = nn.Linear(input_dim, d_model)

        # Q / K / V（多头）
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, input_dim)

        # 可学习衰减梯度参数（每头）
        self.alpha = nn.Parameter(
            torch.full((num_heads,), float(alpha_init)))
        self.beta = nn.Parameter(
            torch.full((num_heads,), float(beta_init)))

        # 内容-空间门控：融合注意力输出与空间显著性
        self.attn_gate = nn.Sequential(
            nn.Linear(input_dim + 1, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, 1),
            nn.Sigmoid(),
        )

        self._input_proj_dyn: Optional[nn.Linear] = None
        self._last_attended: Optional[torch.Tensor] = None

    # ── 空间偏差 ──
    def _spatial_bias(self, positions: torch.Tensor) -> torch.Tensor:
        """由空间坐标生成 (B, 1, N, N) 空间偏差（远近衰减 × 高层显著）。

        距离衰减：查询 i → 源 j，近距源获得更高注意力（近强远弱）。
        高度层级：被关注源 j 高度越高权重越大（高层语义信息源更受关注）。

        positions: (B, N, D)；D≥2 时前 D-1 维为距离坐标，末维为高度。
        """
        B, N, D = positions.shape
        pos_i = positions.unsqueeze(2)          # (B, N, 1, D)
        pos_j = positions.unsqueeze(1)          # (B, 1, N, D)
        diff = pos_i - pos_j                    # (B, N, N, D)
        if D >= 2:
            dist = torch.norm(diff[..., :-1], dim=-1)          # (B, N, N)
        else:
            dist = torch.abs(diff[..., 0])
        # 距离衰减梯度（近强远弱，|alpha| 保梯度活跃）
        decay = torch.exp(-torch.abs(self.alpha).view(1, -1, 1, 1)
                          * dist.unsqueeze(1))                 # (B,1,N,N)
        # 高度层级权重（被关注源 j 高度越高越显著，beta 可学习）
        j_h = positions[..., -1].unsqueeze(1).unsqueeze(-1)    # (B,1,N,1)
        height_w = torch.sigmoid(self.beta.view(1, -1, 1, 1) * j_h)
        return decay * height_w                                # (B,1,N,N)

    def _ensure_positions(
        self, x: torch.Tensor, positions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """坐标缺失时按序列位置降级（i/N 作远近近似，末维恒 0 作高度）。"""
        if positions is None:
            B, N = x.shape[0], x.shape[1]
            pos = torch.arange(N, device=x.device, dtype=x.dtype).view(1, N, 1)
            pos = pos.expand(B, N, 1).float() / max(float(N), 1.0)
            return pos
        if positions.dim() == 2:
            return positions.unsqueeze(1).expand(
                positions.shape[0], x.shape[1], -1)
        return positions

    def forward(
        self, x: torch.Tensor, positions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """前向：特征 → 空间感知注意力输出。

        x: (B, N, input_dim) 或 (B, input_dim)。
        positions: (B, N, spatial_dim)，可为 None（降级为序列位置）。
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.size(-1) != self.input_dim:
            if (self._input_proj_dyn is None
                    or self._input_proj_dyn.in_features != x.size(-1)):
                self._input_proj_dyn = nn.Linear(
                    x.size(-1), self.input_dim, device=x.device)
            x = self._input_proj_dyn(x)

        B, N, _ = x.shape
        h = self.head_dim

        # 空间偏差
        pos = self._ensure_positions(x, positions)
        spatial_bias = self._spatial_bias(pos)                 # (B,1,N,N)

        # 多头 Q/K/V
        q = self.q_proj(self.input_proj(x)).view(B, N, self.num_heads, h)
        k = self.k_proj(self.input_proj(x)).view(B, N, self.num_heads, h)
        v = self.v_proj(self.input_proj(x)).view(B, N, self.num_heads, h)
        q = q.transpose(1, 2)                                  # (B,heads,N,h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 空间感知注意力：注入距离衰减×高度权重
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(h)
        scores = scores + self.spatial_gamma * spatial_bias    # (B,heads,N,N)
        attn = F.softmax(scores, dim=-1)

        attended = torch.matmul(attn, v)                       # (B,heads,N,h)
        attended = attended.transpose(1, 2).contiguous().view(B, N, self.d_model)
        out = self.out_proj(attended)                          # (B,N,input_dim)

        # 空间显著性特征（近距+高度 → 内容-空间门控）
        dist_mean = spatial_bias.mean(dim=(1, 2))              # (B,N)
        height_sig = pos[..., -1]                              # (B,N)
        gate_in = torch.cat([out, dist_mean.unsqueeze(-1)], dim=-1)
        gate = self.attn_gate(gate_in)                         # (B,N,1)
        gated = out * gate

        # 记录跨步状态（detach，供 get_state）
        self._last_attended = gated.detach()

        return {
            "attended_output": gated.squeeze(1) if N == 1 else gated,
            "attention_weights": attn,
            "distance": torch.norm(
                pos.unsqueeze(2) - pos.unsqueeze(1), dim=-1),
            "gate": gate.squeeze(-1),
            "alpha": self.alpha,
            "beta": self.beta,
        }

    # ── TrainableComponent 接口 ──
    def get_component_name(self) -> str:
        return "spatial_gradient_attention"

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self) -> ComponentTrainConfig:
        if getattr(self, "_train_config", None) is None:
            self._train_config = ComponentTrainConfig(
                name=self.get_component_name(),
                enabled=True,
                learning_rate=1e-4,
                weight_decay=1e-5,
                freeze=False,
                grad_clip=1.0,
                loss_weight=0.2,
                train_every_n_steps=1,
            )
        return self._train_config

    def is_trainable(self) -> bool:
        cfg = self.get_train_config()
        return cfg.enabled and not cfg.freeze

    def get_state(self, batch_size: int = 2) -> torch.Tensor:
        """[P177] 脑区状态嵌入（用最近 forward 输出，否则可学习嵌入）。"""
        if (getattr(self, "_last_attended", None) is not None
                and self._last_attended is not None):
            out = self._last_attended
            if out.dim() == 3:
                out = out.mean(dim=1)
            if out.shape[0] != batch_size:
                out = out[:1].expand(batch_size, -1)
            return out
        if not hasattr(self, "_state_embedding") or self._state_embedding is None:
            dev = next(self.parameters()).device
            self._state_embedding = torch.nn.Parameter(
                torch.randn(1, 256, device=dev) * 0.02)
        return self._state_embedding.expand(batch_size, -1)

    def train_step(
        self, batch: Dict[str, Any], global_step: int,
    ) -> TrainStepResult:
        """标准训练接口：空间注意力重建 + 空间选择先验 + 衰减正则。"""
        x = batch.get("multimodal_features")
        if x is None:
            x = batch.get("brain_state")
        if x is None:
            x = batch.get("hidden_state")
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )
        positions = batch.get("spatial_positions")
        if positions is None:
            positions = batch.get("positions")

        # 构造多 token 序列，确保 Q/K 注意力路径有梯度（seq_len=1 时 softmax 恒 1）
        if x.dim() == 2:
            x_in = torch.stack(
                [x, x + 0.01 * torch.randn_like(x)], dim=1)
        else:
            x_in = x

        result = self.forward(x_in, positions)
        attn = result["attention_weights"]                     # (B,heads,N,N)
        dist = result["distance"]                              # (B,N,N)
        pos_ens = self._ensure_positions(x_in, positions)
        height = pos_ens[..., -1] if positions is not None \
            else torch.zeros_like(pos_ens[..., -1])

        # 1) 重建损失（主损失，必有梯度）
        attended = result["attended_output"]
        if attended.dim() == 3:
            target = x_in.mean(dim=1) if x.dim() == 2 else x.mean(dim=1)
            attended = attended.mean(dim=1)
        else:
            target = x if x.dim() == 2 else x.squeeze(1)
        recon_loss = F.mse_loss(attended, target)

        # 2) 空间选择先验：注意力偏向近距（加权距离小）+ 高层（加权高度高）
        attn_mean = attn.mean(dim=1)                           # (B,N,N)
        dist_n = dist / (dist.max() + 1e-6)
        N = attn.shape[-1]
        mask = ~torch.eye(N, device=attn.device, dtype=torch.bool)
        off_diag = attn_mean[:, mask]
        dist_off = dist_n[:, mask]
        spatial_sel = torch.mean(off_diag * dist_off)          # 期望近距高权
        weight_by_source = attn_mean.sum(dim=-1)               # (B,N) 各源总权重
        w_src = weight_by_source / (weight_by_source.sum(dim=-1, keepdim=True) + 1e-6)
        height_prior = -torch.mean(w_src * height)             # 期望高层权重大

        # 3) 衰减正则（防极端）
        decay_reg = 0.01 * (torch.mean(self.alpha ** 2)
                            + torch.mean(self.beta ** 2))

        total_loss = recon_loss + 0.1 * spatial_sel + 0.05 * height_prior + decay_reg

        metrics = {
            "reconstruction_loss": float(recon_loss.item()),
            "spatial_selectivity": float(spatial_sel.item()),
            "height_prior": float(height_prior.item()),
            "decay_reg": float(decay_reg.item()),
            "mean_alpha": float(self.alpha.mean().item()),
            "mean_beta": float(self.beta.mean().item()),
            "mean_gate": float(result["gate"].mean().item()),
            "status": "trained",
        }

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={
                "spatial_attention_reconstruction": recon_loss,
                "spatial_selectivity": spatial_sel,
                "height_prior": height_prior,
            },
        )


__all__ = ["SpatialGradientAttention"]
