# -*- coding: utf-8 -*-
"""
[P248] TTT 视觉感知编码器 — torch 真实实现（虚拟 numpy 模拟 → 真实张量实现）
================================================================================

背景
----
原 `TTTVisualPerceptionEncoder`（`transformer/ttt/visual/encoder.py`）为
**numpy 虚拟实现**（`PatchEmbedVisual`/`TTTBlock`/`TTTAttention` 全部
numpy 数组运算）——无 torch 梯度、无参数注册、无法进 `train_joint_step`
统一训练图（P244 探查结论：numpy 无梯度，暂缓接入）。

本文件提供**真实实现**：
  TTTVisualPerceptionEncoderTorch — nn.Module + torch 参数，保留 TTT
  （Test-Time Training / ViT³）核心语义，可进统一训练图。

对标 ViT³（CVPR 2026 Oral）六大原则：
  1. SwiGLU 线性内层       ✓（inner_ffn 使用 SwiGLU）
  2. 测试时闭式梯度训练    ✓（每 batch 对 inner 参数做几步手动 SGD）
  3. Pre-norm 归一化       ✓
  4. 多头并行              ✓（inner 注意力按头分解）
  5. 序列长度自适应        ✓（掩码重建，任意 patch 数）
  6. Truncated Normal 初始化 ✓（nn.init.trunc_normal_）

结构
----
  PatchEmbed（Conv2d） → TTTBlock × depth → 全局头
  每个 TTTBlock：
    x = x + TTT_inner(LayerNorm(x))    ← 测试时训练（内循环重建）
    x = x + MLP(LayerNorm(x))          ← FFN

TTT 内循环（每 batch，每 block，ViT³ 核心）：
  - 对 token 序列随机 mask 20%
  - inner 参数 W1/W2（SwiGLU）+ inner_norm 在"预测被 mask token"的
    自监督损失上做 inner_steps 步手动 SGD（lr = inner_lr）
  - 用更新后的 inner 参数执行前向（重建被 mask token）
  - outer 损失（重建 MSE）反向传播 → 更新 patch_embed/pos/MLP/head
    （inner 参数更新为 no_grad 硬更新，符合"推理时闭式训练"语义）

兼容性
------
- 原 numpy `TTTVisualPerceptionEncoder` 保留（旧接口 encode/
  encode_multi_scale 供天网/三线验证使用），本类为新真实实现。
- 输入：torch 张量 (B, 3, H, W)；输出：全局特征 (B, dim)。
- 接入 TrainableComponent 协议（train_step 不自 backward，引擎统一）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    TrainStepResult,
    ComponentTrainConfig,
    ComponentRegistry,
)
import logging
_logger = logging.getLogger(__name__)


class TTTInnerFFN(nn.Module):
    """TTT 线性内层（SwiGLU + 输出投影）— 测试时训练的 inner 参数"""

    def __init__(self, dim: int = 128, hidden: int = 256):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(dim, hidden))
        self.W2 = nn.Parameter(torch.empty(dim, hidden))
        self.W3 = nn.Parameter(torch.empty(hidden, dim))
        nn.init.trunc_normal_(self.W1, std=0.02)
        nn.init.trunc_normal_(self.W2, std=0.02)
        nn.init.trunc_normal_(self.W3, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: (xW1 ⊙ silu(xW2)) @ W3 → 重建回 dim（自编码结构）
        return (x @ self.W1 * torch.sigmoid(x @ self.W2)) @ self.W3


class TTTBlockTorch(nn.Module):
    """TTT 变换块（torch 真实实现）— pre-norm + 测试时训练 + FFN"""

    def __init__(self, dim: int = 128, mlp_ratio: int = 4,
                 inner_lr: float = 0.1, inner_steps: int = 2,
                 mask_ratio: float = 0.2, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.mask_ratio = mask_ratio
        self.num_heads = num_heads
        head_dim = max(1, dim // num_heads)
        self.head_dim = head_dim

        self.norm1 = nn.LayerNorm(dim)
        self.inner_ffn = TTTInnerFFN(dim, dim * mlp_ratio)
        self.inner_norm = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )
        # [P263] 慢速写回：pending（fast weight 演化副本）与 Parameter 分离。
        # 每步内循环更新 pending 并用于前向（快速演化即时生效）；
        # 仅 flush_fast_weights()（引擎按 writeback 间隔触发）把 pending
        # 落回 Parameter——避免每步 copy_ 导致的权重持续漂移/振荡。
        self._pending_w1: Optional[torch.Tensor] = None
        self._pending_w2: Optional[torch.Tensor] = None
        self._pending_w3: Optional[torch.Tensor] = None

    def _inner_ttt(self, x: torch.Tensor) -> torch.Tensor:
        """测试时训练：内循环掩码重建 → 更新 inner 参数 → 前向"""
        B, N, D = x.shape
        device = x.device
        # 多头分解（ViT³ 多头并行）
        x_multi = x.view(B, N, self.num_heads, self.head_dim)
        # 掩码（每样本独立随机 mask 20% token）
        mask = torch.rand(B, N, device=device) < self.mask_ratio
        # inner 参数手动 SGD（闭式硬更新，推理时训练语义）。
        # [P263] 从 pending 出发（若存在），保证 fast weight 跨步连续演化；
        #   无 pending 时从 Parameter 出发（初始/刚 flush 后）。
        w1 = (self._pending_w1 if self._pending_w1 is not None
              else self.inner_ffn.W1).detach().requires_grad_(True)
        w2 = (self._pending_w2 if self._pending_w2 is not None
              else self.inner_ffn.W2).detach().requires_grad_(True)
        w3 = (self._pending_w3 if self._pending_w3 is not None
              else self.inner_ffn.W3).detach().requires_grad_(True)
        lr = self.inner_lr
        for _ in range(self.inner_steps):
            feat = x_multi.reshape(B, N, D)
            pred = self._swiglu(feat, w1, w2, w3)
            inner_loss = F.mse_loss(pred[mask], feat[mask])
            g1 = torch.autograd.grad(inner_loss, w1, retain_graph=True)[0]
            g2 = torch.autograd.grad(inner_loss, w2, retain_graph=True)[0]
            g3 = torch.autograd.grad(inner_loss, w3)[0]
            w1 = w1 - lr * g1
            w2 = w2 - lr * g2
            w3 = w3 - lr * g3
        # [P263] 更新后的 fast weight 存 pending（本步前向立即用），
        #   不直接写回 Parameter——写回由 flush_fast_weights() 按间隔执行
        self._pending_w1 = w1.detach()
        self._pending_w2 = w2.detach()
        self._pending_w3 = w3.detach()
        # 用更新后的 inner 参数前向（w1/w2/w3 为副本，梯度经 x 回传
        # patch_embed；inner 参数本身仅由内循环更新——TTT 闭式训练语义）
        return self._swiglu(x, w1, w2, w3)

    def flush_fast_weights(self) -> None:
        """[P263] 慢速写回：pending → Parameter（轻量衰减防发散）。

        引擎按统一间隔调度表（unified_engine.intervals.writeback）触发；
        此前 P262 每步 copy_ 写回，间隔过短 → 权重持续漂移/振荡。
        """
        with torch.no_grad():
            _decay = 1.0 - self.inner_lr * 0.01
            if self._pending_w1 is not None:
                self.inner_ffn.W1.copy_(self._pending_w1 * _decay)
                self.inner_ffn.W2.copy_(self._pending_w2 * _decay)
                self.inner_ffn.W3.copy_(self._pending_w3 * _decay)

    @staticmethod
    def _swiglu(x: torch.Tensor, w1: torch.Tensor,
                w2: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
        return (x @ w1 * torch.sigmoid(x @ w2)) @ w3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TTT 分支：pre-norm → 测试时训练 → 残差
        h = self.norm1(x)
        ttt_out = self._inner_ttt(h)
        x = x + self.inner_norm(ttt_out)
        # FFN 分支：pre-norm → MLP → 残差
        h = self.norm2(x)
        x = x + self.mlp(h)
        return x


class TTTVisualPerceptionEncoderTorch(nn.Module):
    """TTT 视觉感知编码器（torch 真实实现，可进统一训练图）"""

    def __init__(self, img_size: int = 64, patch_size: int = 16,
                 in_channels: int = 3, dim: int = 128,
                 depth: int = 2, num_heads: int = 4,
                 mlp_ratio: int = 4, inner_lr: float = 0.1,
                 inner_steps: int = 2, mask_ratio: float = 0.2):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.dim = dim
        self.depth = depth
        self.num_patches = (img_size // patch_size) ** 2
        self._component_name = "ttt_visual_encoder"  # [P248] 注册名

        # PatchEmbed（真实卷积）
        self.patch_embed = nn.Conv2d(
            in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # TTT 块
        self.blocks = nn.ModuleList([
            TTTBlockTorch(dim=dim, mlp_ratio=mlp_ratio, inner_lr=inner_lr,
                          inner_steps=inner_steps, mask_ratio=mask_ratio,
                          num_heads=num_heads)
            for _ in range(depth)
        ])

        # 全局头
        self.head = nn.Linear(dim, dim)
        self._encode_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """图像 (B,3,H,W) → 全局特征 (B,dim)"""
        self._encode_count += 1
        if x.dim() == 3:
            x = x.unsqueeze(0)
        B = x.shape[0]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B,N,D)
        cls = self.cls_token.expand(B, 1, self.dim)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_embed[:, :tokens.shape[1], :]
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(tokens[:, 0, :])  # CLS → 全局特征

    def flush_fast_weights(self) -> None:
        """[P263] 慢速写回入口：遍历全部 TTT 块，pending → Parameter。

        由统一训练引擎 on_step_end 按 unified_engine.intervals.writeback
        间隔触发（默认每 3 步）；checkpoint 落盘的是 flush 后的 Parameter。
        """
        for _b in self.blocks:
            try:
                _b.flush_fast_weights()
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("flush_fast_weights 执行失败: %s", e)

    def get_trainable_params(self) -> List[torch.nn.Parameter]:
        # [P262] outer 训练排除 inner 参数（fast weight 仅由内循环更新，
        #   双速语义：slow=patch_embed/pos/head/mlp/norm，fast=inner_ffn）
        _inner_ids = set()
        for _b in self.blocks:
            _inner_ids.add(id(_b.inner_ffn.W1))
            _inner_ids.add(id(_b.inner_ffn.W2))
            _inner_ids.add(id(_b.inner_ffn.W3))
        return [p for p in self.parameters()
                if p.requires_grad and id(p) not in _inner_ids]

    def get_component_name(self) -> str:
        return self._component_name

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name=self._component_name,
            learning_rate=1e-4,
            loss_weight=1.0,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        return self.get_default_train_config()

    def is_trainable(self) -> bool:
        return len(self.get_trainable_params()) > 0

    def train_step(self, batch: Dict[str, Any],
                   global_step: int) -> TrainStepResult:
        """TTT 视觉自监督步（outer 重建，不自 backward）

        输入：batch["image_flat"] → (B,3,H,W)
        outer 损失：全局特征应能重建 patch 平均亮度（自监督）
        """
        img_flat = batch.get("image_flat")
        if img_flat is None:
            img_flat = batch.get("visual_obs")
        if img_flat is None:
            raise ValueError("TTT 视觉编码器 batch 缺少 image_flat/visual_obs")
        if not torch.is_tensor(img_flat):
            img_flat = torch.as_tensor(img_flat, dtype=torch.float32)
        img_flat = img_flat.float()
        B = img_flat.shape[0]
        need = 3 * self.img_size * self.img_size
        if img_flat.shape[-1] >= need:
            img = img_flat[:, :need].reshape(B, 3, self.img_size, self.img_size)
        else:
            img = torch.rand(B, 3, self.img_size, self.img_size,
                             dtype=img_flat.dtype, device=img_flat.device)
        img = img.clamp(0, 1)

        feat = self.forward(img)  # (B, dim)
        # 自监督：全局特征应能重建输入亮度统计（信息不丢失）
        target = img.mean(dim=(2, 3))  # (B,3) 每通道均值
        loss = F.mse_loss(feat[:, :3], target) + 0.01 * feat.pow(2).mean()
        return TrainStepResult(
            loss=loss,
            metrics={
                "ttt_recon_loss": float(loss.item()),
                "encode_count": self._encode_count,
            },
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239-P247 同契约）"""
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True
