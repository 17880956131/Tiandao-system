# -*- coding: utf-8 -*-
"""P762 潜在时间子网（TemporalSubNetwork, TSN）——Tadpole 三柱·柱2

背景（三能力审计 + 柱1 接口）：
  柱1 WholeBrainAE（P760）已建共享 128 维潜在重建层（enabled:false 待生产翻 true）。
  三能力审计定论：**预测能力缺口 = spontaneous_evolve 手工扩散+噪声+软阈值无可训练时间参数**
  ——P737/P739 lr 调不动的根因是"演化不可学"（lr 调度实证未改善，瓶颈在演化机制非步长）。

柱2 目标：把"认知 128 维潜在的时间演化"变成**可训练**。
  Tadpole-DFT 模式：冻结重建表示，只训时间子网小 lr。

设计决策（实查后定）：
1. TSN 结构：z_t(128) → tsn_core(128→256→128) → Δz → z_{t+1}=z_t+Δz（残差连接）。
   残差连接关键：网络学习"速度/增量"而非完整下一状态，训练稳定不发散。
   输出 LayerNorm 归一化稳定幅度。

2. 与 spontaneous_evolve 的关系：**并存**（非替代）。
   - spontaneous_evolve 操作在 4D (T,E,R,S=256) 矩阵状态上——手工扩散+噪声+软阈值+意识调制。
   - TSN 操作在 128 维共享潜在上——学习型演化算子。
   - 两者在不同抽象层，不冲突。TSN 不修改 spontaneous_evolve 代码路径。
   - P757 意识反馈注入点（_apply_consciousness_feedback_modulation）在 spontaneous_evolve
     循环内，保持不动——闭环不断。
   - 未来接线方向（本线不做）：TSN 输出可调制 diffusion_coeff 或加学习偏置到潜层演化。

3. 训练目标：自监督同源 latent 相邻步。
   - train_step 内：matrix_compact(B,256) → state_to_latent → z_t(128)
   - 手工一步扩散 mc_next = 0.9*mc + 0.1*局部均值 + 小噪声 → z_{t+1}_true = encode(mc_next).detach()
   - TSN 预测 z_{t+1}_pred = z_t + tsn_core(z_t)，loss = MSE(pred, true)
   - **诚实边界**：这是自监督合成相邻步，非真实时序数据；学到的是"潜在空间的平滑演化算子"。

4. 冻结策略：WholeBrainAE encoders 由其自身 frozen_encoders 配置控制（柱1 已备接口）。
   TSN 只训自身 tsn_core + state_to_latent 参数，lr_scale=0.1（小 lr，P739 教训：不动全体 lr）。

P145 合规红线：
  - 继承 BaseTrainableComponent，train_step 返回带 grad_fn 的 TrainStepResult
  - 组件内零 optimizer / 零 backward / 零 step
  - 由 WholeBrainTrainingEngine.train_component_step 统一 backward + optimizer.step
  - 注册进 trainable_components.yaml（enabled 默认 false）
"""
from __future__ import annotations

import collections
import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult, ComponentTrainConfig

logger = logging.getLogger("P762.TSN")


class TemporalSubNetwork(BaseTrainableComponent):
    """潜在时间子网——学习 128 维共享潜在的时间演化算子（P145 组件）。

    Tadpole-DFT：冻结重建表示，只训时间子网。残差连接 z_{t+1}=z_t+MLP(z_t)。
    """

    def __init__(
        self,
        input_dim: int = 256,  # [P765] 真实 compact=2*state_dim=2*128=256（arch_dims 实解）
        latent_dim: int = 128,
        hidden_dim: int = 256,
        diffusion_coeff: float = 0.9,
        noise_level: float = 0.05,
        lr_scale: float = 0.1,
        pair_source: str = "real",   # [P765] "real"=真实时序对(隔 pair_skip 步)；"hand"=原手工扩散
        pair_skip: int = 3,         # [P765] 隔 K 步配对（探针实测 K=3 relative Δ≈1.9% 可学）
        buffer_maxlen: int = 16,     # [P765] 真实 compact 环形缓冲长度
        enabled: bool = True,
        **_ignored: Any,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.diffusion_coeff = float(diffusion_coeff)
        self.noise_level = float(noise_level)
        self.lr_scale = float(lr_scale)
        self.pair_source = str(pair_source)
        self.pair_skip = max(1, int(pair_skip))
        self.buffer_maxlen = max(self.pair_skip + 2, int(buffer_maxlen))
        self._enabled = bool(enabled)

        # [P765] 真实时序环形缓冲：存 detached compact 快照（跨训练步累积真实时间对）。
        # 不空转——未暖机时降级手工扩散目标，保证任何批次可学（与原范式一致）。
        self._pair_buffer: "collections.deque[torch.Tensor]" = collections.deque(maxlen=self.buffer_maxlen)

        # ── 状态→潜在投影（自监督数据生成用；轻量 512→128）──
        self.state_to_latent = nn.Sequential(
            nn.Linear(self.input_dim, self.latent_dim),
            nn.GELU(),
            nn.LayerNorm(self.latent_dim),
        )

        # ── TSN 核心：z_t → Δz（残差预测，不直接预测完整状态）──
        self.tsn_core = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )
        self.tsn_norm = nn.LayerNorm(self.latent_dim)

        logger.info(
            "TSN 初始化: input=%d latent=%d hidden=%d | lr_scale=%.2f enabled=%s",
            self.input_dim, self.latent_dim, self.hidden_dim,
            self.lr_scale, self._enabled,
        )

    # ── TrainableComponent 接口 ────────────────────────────
    def get_component_name(self) -> str:
        return "temporal_sub_network"

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=self._enabled,
            learning_rate=1e-3 * self.lr_scale,  # 小 lr（P739 教训）
            weight_decay=0.0,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

    # ── 自监督相邻步目标生成 ────────────────────────────────
    def _make_adjacent_target(self, mc: torch.Tensor) -> torch.Tensor:
        """对 matrix_compact 做一步手工扩散，返回 next compact（detach 在调用方做）。

        扩散方程（参照 spontaneous_evolve 的 1D 简化）：
          mc_next = diffusion_coeff * mc + (1-diffusion_coeff) * local_avg + noise
        local_avg = batch 内邻居均值（沿 batch 维做平滑，模拟空间扩散）。
        """
        B = mc.shape[0]
        if B < 2:
            local_avg = mc
        else:
            # 沿 batch 维左右邻居均值（1D 扩散的批量内近似）
            left = torch.roll(mc, 1, dims=0)
            right = torch.roll(mc, -1, dims=0)
            local_avg = 0.5 * (left + right)
        mc_next = (
            self.diffusion_coeff * mc
            + (1.0 - self.diffusion_coeff) * local_avg
            + torch.randn_like(mc) * self.noise_level
        )
        return mc_next

    def predict_next_latent(self, z_t: torch.Tensor) -> torch.Tensor:
        """TSN 前向：z_t → z_{t+1}_pred（残差连接）。供生产/探针调用。"""
        delta = self.tsn_core(z_t)
        z_next = z_t + delta
        return self.tsn_norm(z_next)

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """P145 标准训练步：自监督相邻潜在预测。

        batch 期望键：
          matrix_compact: (B, input_dim)  矩阵紧凑状态（与 WholeBrainAE 同键）
        缺失时生成随机自监督数据（与 WholeBrainAE 同范式，保证任何批次可学）。

        [P765] pair_source="real"：从环形缓冲取 pair_skip 步前的真实 compact 作 z_t，
          当前 compact 作 z_{t+K}_true——真实时间分离对（非手工扩散）。
          缓冲未暖机（长度≤pair_skip）时降级手工扩散目标，保证任何批次可学。
        """
        device = next(self.parameters()).device
        B = int(batch.get("batch_size", 4))

        # 组装 matrix_compact（缺则随机）
        mc = batch.get("matrix_compact")
        if mc is None:
            mc = torch.randn(B, self.input_dim, device=device)
        else:
            mc = mc if isinstance(mc, torch.Tensor) else torch.as_tensor(mc)
            mc = mc.float().to(device)
            if mc.dim() == 1:
                mc = mc.unsqueeze(0)

        use_real = (self.pair_source == "real") and (len(self._pair_buffer) > self.pair_skip)
        if use_real:
            # [P765] 真实时序对：past = K 步前缓冲快照，future = 当前 mc
            mc_past = self._pair_buffer[0].to(device)  # detached 历史快照
            # [P768] batch 波动对齐：历史缓冲 batch 与当前批 batch 不等时截断到 min
            #   （P767 三柱 batch 波动同源——每步 batch 3 vs 4 变化致 (3,256)-(4,256) RuntimeError）
            min_bs = min(mc.shape[0], mc_past.shape[0])
            mc = mc[:min_bs]
            mc_past = mc_past[:min_bs]
            z_t = self.state_to_latent(mc_past)              # 过去潜在（带 grad）
            with torch.no_grad():
                z_tp1_true = self.state_to_latent(mc).detach()   # 真实未来潜在目标
                natural_delta = float(torch.norm(mc - mc_past, dim=1).mean().item())
            pair_mode = "real"
        else:
            # 手工扩散降级（缓冲未暖机或显式 pair_source=hand）
            z_t = self.state_to_latent(mc)  # (B, 128)
            with torch.no_grad():
                mc_next = self._make_adjacent_target(mc)
                z_tp1_true = self.state_to_latent(mc_next).detach()
                natural_delta = float(torch.norm(mc_next - mc, dim=1).mean().item())
            pair_mode = "hand"

        # 把当前真实 compact 压入缓冲（detach，不建图）供后续步配对
        self._pair_buffer.append(mc.detach().cpu())

        # z_{t+1}_pred = z_t + tsn_core(z_t)（残差预测，有 grad）
        z_tp1_pred = self.predict_next_latent(z_t)

        # 损失：预测下一潜在 vs 真实下一潜在
        loss = F.mse_loss(z_tp1_pred, z_tp1_true)

        metrics: Dict[str, float] = {
            "tsn_loss": float(loss.item()),
            "z_dim": float(z_t.shape[-1]),
            "delta_norm": float(torch.norm(z_tp1_pred - z_t).item()),
            "natural_delta": natural_delta,   # [P765] 真实时间对分离幅度
            "pair_mode": 1.0 if pair_mode == "real" else 0.0,
            "buf_len": float(len(self._pair_buffer)),
        }

        return TrainStepResult(loss=loss, metrics=metrics)
