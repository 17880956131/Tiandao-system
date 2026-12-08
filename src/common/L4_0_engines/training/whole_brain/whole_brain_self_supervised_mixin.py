# -*- coding: utf-8 -*-
"""
WholeBrainSelfSupervisedMixin — 自监督预训练 Mixin

[P360] 从 SelfSupervisedTrainer 独立训练器迁移，
统一接入 WholeBrainTrainingEngine 的 pipeline_steps。

[P361] 重写为 PyTorch 张量实现，有 grad_fn，可接入统一计算图。
[P361] 接入实际视觉编码器组件（VisionEncoderL425）。

功能：
- JEPA 损失计算
- VICReg 损失计算
- 对比学习损失计算

依赖：WholeBrainTrainingEngine（通过 self._config / self._device 等）
创建时间：2026-09-21
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
_logger = logging.getLogger(__name__)

_log = logging.getLogger(__name__)


def _stable_hard_target_ce(z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """数值稳定 hard-target CE（arXiv 2610.31642 式(5)(6)）。

    每样本 loss = log(1 + Σ_{j≠t} exp(z_j - z_t)) = softplus(LSE_{j≠t}(z_j - z_t))，
    log 空间用 torch.logsumexp（内部显式减 max），目标槽排除出 LSE。
    避免原生 softmax 路径在 margin ≳ 16.6 时 1+e^{-m} 舍入为 1.0、目标梯度归零
    （Softmax Collapse）。语义与 F.cross_entropy(hard label, mean) 一致；
    N==1（无负样本）时退化 0，与 F.cross_entropy 一致。
    """
    z = z.float()
    idx = torch.arange(z.shape[0], device=z.device)
    shifted = z - z[idx, labels].unsqueeze(-1)
    mask = torch.ones_like(shifted, dtype=torch.bool)
    mask[idx, labels] = False
    lse = torch.logsumexp(shifted.masked_fill(~mask, float("-inf")), dim=-1)
    return F.softplus(lse).mean()


class WholeBrainSelfSupervisedMixin:
    """自监督预训练 Mixin — 接入全脑训练引擎"""

    def _get_device(self, role: Optional[str] = None) -> str:
        """获取设备（对齐 WholeBrainTrainingEngine）

        Args:
            role: 可选，设备角色路径（如 "training.jepa_predictor"）。
                  如果提供，用 DeviceRoleResolver 解析；否则用全局 self._device。
        """
        if role is not None:
            try:
                from common.L2_0_tools.hardware.device_role import DeviceRoleResolver
                resolver = DeviceRoleResolver.get_instance()
                device = resolver.resolve(role)
                if device:
                    return device
            except Exception as e:
                _logger.warning("_get_device 执行失败: %s", e)
        return getattr(self, '_device', 'cpu')

    def _to_device(self, tensor: torch.Tensor, role: Optional[str] = None) -> torch.Tensor:
        """把张量移到指定角色的设备"""
        device = self._get_device(role)
        if tensor.device.type != device:
            return tensor.to(device)
        return tensor

    def _get_vision_encoder(self):
        """从全脑模型获取视觉编码器

        优先从组件注册表获取，如果没有就返回 None。
        """
        # 尝试从 orchestrator 获取
        orchestrator = getattr(self, '_orchestrator', None)
        if orchestrator is not None:
            # 尝试从模型里找视觉编码器
            model = getattr(orchestrator, 'model', None)
            if model is not None:
                # 常见的属性名
                for attr in ['vision_encoder', 'vision_region', 'encoder', 'visual_encoder']:
                    enc = getattr(model, attr, None)
                    if enc is not None and hasattr(enc, 'forward'):
                        return enc

        # 尝试从 self.components 获取
        components = getattr(self, '_components', {})
        for name, comp in components.items():
            if 'vision' in name.lower() and hasattr(comp, 'forward'):
                return comp

        return None

    def _compute_self_supervised_loss(self, batch: Dict[str, Any], global_step: int) -> Optional[torch.Tensor]:
        """计算自监督预训练损失（pipeline_steps 步骤入口）

        从 unified_training.yaml 的 self_supervised_pretraining 配置读取参数。
        默认 enabled: false，只有在预训练阶段才开启。
        """
        cfg = getattr(self, '_config', {}).get('self_supervised_pretraining', {})
        if not cfg.get('enabled', False):
            return None

        interval = cfg.get('interval', 10)
        if global_step % interval != 0:
            return None

        # 对齐 batch 里的张量到全局设备
        global_device = self._get_device()
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = self._to_device(v)

        total_loss = torch.tensor(0.0, device=global_device)
        components = cfg.get('components', [])
        has_any_loss = False

        for comp_cfg in components:
            if not comp_cfg.get('enabled', False):
                continue

            comp_name = comp_cfg.get('name', '')
            # 按角色解析设备
            role = f"training.{comp_name}"
            comp_device = self._get_device(role)

            try:
                if comp_name == 'jepa_predictor':
                    loss = self._compute_jepa_loss(batch, comp_cfg)
                elif comp_name == 'vicreg_projector':
                    loss = self._compute_vicreg_loss(batch, comp_cfg)
                elif comp_name == 'contrastive_learner':
                    loss = self._compute_contrastive_loss(batch, comp_cfg)
                else:
                    continue

                if loss is not None:
                    total_loss = total_loss + loss
                    has_any_loss = True
                    _log.debug(f"[自监督] {comp_name} loss: {loss.item():.4f}")
            except Exception as e:
                _log.warning(f"[自监督] {comp_name} 计算失败: {e}")

        return total_loss if has_any_loss else None

    def _compute_jepa_loss(self, batch: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[torch.Tensor]:
        """JEPA 损失（联合嵌入预测架构）— PyTorch 实现

        公式：L = ||z_t1_pred - stopgrad(z_t1_target)||^2

        优先使用实际视觉编码器编码图像。
        如果没有提供预计算的 embedding，就用实际 encoder 现场编码。
        """
        # 优先用预计算的 embedding
        z_t1_pred = batch.get('z_t1_pred')
        z_t1_target = batch.get('z_t1_target')

        if z_t1_pred is None or z_t1_target is None:
            # 降级：用实际视觉编码器编码
            images_t = batch.get('images_t')
            if images_t is None:
                images_t = batch.get('images')
            images_t1 = batch.get('images_t1')

            if images_t is None or images_t1 is None:
                return None

            # 获取视觉编码器
            encoder = self._get_vision_encoder()
            if encoder is None:
                _log.debug("[JEPA] 未找到视觉编码器，跳过")
                return None

            # 编码
            try:
                if hasattr(encoder, 'encode_flat') and images_t.dim() == 2:
                    z_t = encoder.encode_flat(images_t)
                    z_t1_target = encoder.encode_flat(images_t1).detach()
                else:
                    z_t = encoder(images_t)
                    z_t1_target = encoder(images_t1).detach()
            except Exception as e:
                _log.warning(f"[JEPA] 视觉编码器编码失败: {e}")
                return None

            # 预测（如果有 predictor）
            predictor = getattr(self, '_jepa_predictor', None)
            if predictor is None:
                # 没有 predictor，用简单的恒等预测作为 placeholder
                z_t1_pred = z_t
            else:
                action = batch.get('action', torch.zeros(z_t.shape[0], 16, device=z_t.device))
                z_t1_pred = predictor(z_t, action)

        loss_type = cfg.get('loss_type', 'mse')
        stop_grad = cfg.get('stop_gradient', True)

        # JEPA 核心：target 要 stop-gradient
        if stop_grad and z_t1_target.requires_grad:
            z_t1_target = z_t1_target.detach()

        if loss_type == 'mse':
            loss = F.mse_loss(z_t1_pred, z_t1_target)
        elif loss_type == 'smooth_l1':
            loss = F.smooth_l1_loss(z_t1_pred, z_t1_target)
        else:
            loss = F.mse_loss(z_t1_pred, z_t1_target)

        return loss

    def _compute_vicreg_loss(self, batch: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[torch.Tensor]:
        """VICReg 损失（方差-不变性-协方差正则化）— PyTorch 实现"""
        z1 = batch.get('z1')
        z2 = batch.get('z2')

        if z1 is None or z2 is None:
            return None

        sim_weight = cfg.get('sim_weight', 25.0)
        var_weight = cfg.get('var_weight', 25.0)
        cov_weight = cfg.get('cov_weight', 1.0)

        batch_size = z1.shape[0]

        # 1. 不变性损失（Invariance）
        inv_loss = F.mse_loss(z1, z2)

        # 2. 方差损失（Variance）
        std_z1 = torch.sqrt(z1.var(dim=0) + 1e-4)
        std_z2 = torch.sqrt(z2.var(dim=0) + 1e-4)
        var_loss = torch.mean(F.relu(1.0 - std_z1)) + torch.mean(F.relu(1.0 - std_z2))

        # 3. 协方差损失（Covariance）
        z1_centered = z1 - z1.mean(dim=0)
        z2_centered = z2 - z2.mean(dim=0)
        cov_z1 = (z1_centered.T @ z1_centered) / (batch_size - 1)
        cov_z2 = (z2_centered.T @ z2_centered) / (batch_size - 1)
        off_diag = ~torch.eye(cov_z1.shape[0], dtype=torch.bool, device=z1.device)
        cov_loss = (cov_z1[off_diag] ** 2).mean() + (cov_z2[off_diag] ** 2).mean()

        loss = sim_weight * inv_loss + var_weight * var_loss + cov_weight * cov_loss
        return loss

    def _compute_contrastive_loss(self, batch: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[torch.Tensor]:
        """对比学习损失（InfoNCE）— PyTorch 实现"""
        query = batch.get('query')
        positive = batch.get('positive')
        negatives = batch.get('negatives')

        if query is None or positive is None:
            return None

        temperature = cfg.get('temperature', 0.07)

        query = F.normalize(query, dim=-1)
        positive = F.normalize(positive, dim=-1)

        pos_sim = torch.sum(query * positive, dim=-1, keepdim=True) / temperature

        if negatives is not None and len(negatives) > 0:
            neg_sim = torch.cat([torch.sum(query * neg, dim=-1, keepdim=True) / temperature for neg in negatives], dim=-1)
            logits = torch.cat([pos_sim, neg_sim], dim=-1)
        else:
            logits = pos_sim

        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=query.device)
        # [arXiv 2610.31642 式(5)(6)] 数值稳定 CE，替代裸 F.cross_entropy
        loss = _stable_hard_target_ce(logits, labels)

        return loss
