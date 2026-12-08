# -*- coding: utf-8 -*-
"""
感知训练 Mixin — 感知编码-重建-认知对齐训练步骤。

提取自 TiandaoCoreModel.train_sensory_step()，
供 SelfAssemblingModel 等模型共用。

要求宿主类有:
  - self.sensory_encoder / self.sensory_decoder (或 encode_sensory/decode_sensory)
  - self.d_model: int
  - self.recon_criterion: loss function (或默认 MSELoss)
"""
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = get_logger("sensory_trainer")


class SensoryTrainerMixin:
    """感知训练步骤 Mixin。

    宿主类必须实现:
      - self.encode_sensory(sensory) -> latent
      - self.decode_sensory(latent) -> recon
      - self.d_model: int
    """

    def train_sensory_step(
        self,
        sensory: torch.Tensor,
        cognitive_state: Optional[torch.Tensor] = None,
        coherence: Optional[float] = None,
        entropy: Optional[float] = None,
    ) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """感知训练步骤。

        Args:
            sensory: 输入张量 [B, sensory_dim] 或 [1, sensory_dim]
            cognitive_state: 外部 Bridge 提供的认知态（可选）
            coherence: 外部 Bridge 的一致性指标（可选）
            entropy: 外部 Bridge 的熵指标（可选）
        """
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()

        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        recon, latent = self.encode_sensory(sensory), None
        if hasattr(self, '_full_sensory_pass'):
            recon, latent = self._full_sensory_pass(sensory)
        else:
            latent = self.encode_sensory(sensory)
            recon = self.decode_sensory(latent)

        # 重建损失
        recon_criterion = getattr(self, 'recon_criterion', None)
        if recon_criterion is None:
            recon_criterion = nn.MSELoss()
        if recon.shape != sensory.shape:
            # [P723] 重建输出与输入维度失配防御（编码器/解码器维配置漂移，
            # 如 recon=256 vs sensory=128）：展平后按最小维对齐计算重建损失，
            # 不抛 MSE 维度失配中断训练（P714 C 类模式；真实修复=宿主解码器
            # 输出维对齐，遗留专项见 P723 文档）
            r_flat = recon.reshape(recon.shape[0], -1)
            s_flat = sensory.reshape(sensory.shape[0], -1)
            if r_flat.shape[-1] != s_flat.shape[-1]:
                d = min(r_flat.shape[-1], s_flat.shape[-1])
                r_flat = r_flat[:, :d]
                s_flat = s_flat[:, :d]
            recon_loss = recon_criterion(r_flat, s_flat)
        else:
            recon_loss = recon_criterion(recon, sensory)

        # 认知对齐损失
        cognitive_loss_val = torch.tensor(0.0, device=device)
        if cognitive_state is not None and latent is not None:
            try:
                cs = cognitive_state.to(device).float().unsqueeze(0)
                hidden_dim = self.d_model * 2
                if cs.size(-1) != hidden_dim:
                    cs_proj = torch.zeros(
                        cs.size(0), hidden_dim, device=device
                    )
                    copy_size = min(cs.size(-1), hidden_dim)
                    cs_proj[:, :copy_size] = cs[:, :copy_size]
                    cs = cs_proj
                latent_proj = torch.zeros_like(cs)
                l_size = min(latent.size(-1), hidden_dim)
                latent_proj[:, :l_size] = latent[:, :l_size]
                cognitive_loss_val = F.mse_loss(latent_proj, cs) * 0.05
            except Exception:
                cognitive_loss_val = torch.tensor(0.0, device=device)

        # 额外指标损失
        extra_metrics_loss = torch.tensor(0.0, device=device)
        if coherence is not None or entropy is not None:
            try:
                if coherence is not None:
                    coh_t = torch.tensor(
                        coherence, dtype=torch.float32, device=device
                    )
                    extra_metrics_loss = extra_metrics_loss + F.mse_loss(
                        coh_t, torch.tensor(0.5, dtype=torch.float32,
                                           device=device)
                    ) * 0.01
                if entropy is not None:
                    ent_t = torch.tensor(
                        entropy, dtype=torch.float32, device=device
                    )
                    extra_metrics_loss = extra_metrics_loss + F.mse_loss(
                        ent_t, torch.tensor(0.3, dtype=torch.float32,
                                           device=device)
                    ) * 0.01
            except Exception as e:
                _logger.debug("train_sensory_step 操作失败: %s", e)

        total_loss = recon_loss + cognitive_loss_val + extra_metrics_loss
        total_loss.backward()

        pipeline_label = "autoencoder"
        if cognitive_state is not None:
            pipeline_label = "sensory+external_bridge"

        metrics = {
            "recon_loss": float(recon_loss.item()),
            "cognitive_loss": float(cognitive_loss_val.item()),
            "latent_norm": float(latent.norm().item()) if latent is not None else 0.0,
            "pipeline": pipeline_label,
        }

        if not hasattr(self, '_last_cognitive_metrics'):
            self._last_cognitive_metrics = {}
        self._last_cognitive_metrics = {
            "coherence": float(coherence) if coherence is not None else 0.0,
            "entropy": float(entropy) if entropy is not None else 0.0,
            "pipeline": pipeline_label,
        }

        return metrics

    def get_cognitive_metrics(self) -> Dict[str, float]:
        """获取最近一次感知训练的指标。"""
        if not hasattr(self, '_last_cognitive_metrics'):
            return {}
        return dict(self._last_cognitive_metrics)

    # [P370] 标准 TrainableComponent 接口适配器
    def train_step(self, batch: Dict, global_step: int):
        """[P370] 标准训练步骤适配器：把 train_sensory_step 包装为 TrainStepResult。

        所有继承 SensoryTrainerMixin 的组件自动获得标准 train_step 接口，
        无需各自重复实现。旧 train_sensory_step 保留向后兼容。
        """
        from common.L1_0_definitions.trainer_types import TrainStepResult
        # [P723] 显式 None 检查替代 or 链：多元素 Tensor 的 bool() 歧义
        # （RuntimeError: Boolean value of Tensor with more than one value is ambiguous）
        sensory = batch.get("sensory_features")
        if sensory is None:
            sensory = batch.get("visual_features")
        if sensory is None:
            sensory = batch.get("audio_features")
        if sensory is None:
            sensory = batch.get("images")
            if sensory is not None and sensory.dim() == 4:
                sensory = sensory.reshape(sensory.shape[0], -1)
        if sensory is None:
            return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})
        cognitive_state = batch.get("cognitive_state")
        metrics = self.train_sensory_step(
            sensory=sensory,
            cognitive_state=cognitive_state,
        )
        recon_loss = metrics.get("recon_loss", 0.0)
        return TrainStepResult(
            loss=torch.tensor(recon_loss, requires_grad=True),
            metrics={k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            auxiliary_losses={},
        )
