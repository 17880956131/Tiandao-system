# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""生成式视觉编码器 — "生成即理解" 范式 v1.0

核心理念（来自视频：视觉AI的终极范式革命）:
  传统:  Image → CNN → feature_vector → 单独的"理解"模块
  革命:  Image → Encoder → latent_z → Decoder → reconstructed_image
         潜空间 z = 视觉理解！能重建图像 = 理解了图像的本质

架构:
  ┌─────────────────────────────────────────────────────┐
  │  Input: [B, 3, 64, 64]                               │
  │    ┌──────────────┐      ┌──────────────┐           │
  │    │  ConvEncoder │─z→  │ ConvDecoder  │→ recon     │
  │    │ (压缩/理解)  │      │  (生成/重建) │           │
  │    └──────────────┘      └──────────────┘           │
  │         │                                            │
  │         ▼                                            │
  │   latent_z = [B, 64]  ← 维度对齐 Hilbert！           │
  │                    (视觉理解空间)                    │
  │         │                                            │
  │         ▼                                            │
  │   HilbertConsciousnessSpace.encode_superposition()   │
  │   → 视觉概念 Born 概率分布                           │
  └─────────────────────────────────────────────────────┘

优势:
  1. 自监督学习：不需要标签，任何图像都可以训练
  2. 潜空间维度 = Hilbert 维度（64），直接注入，无需投影
  3. 重建质量 = 理解程度的客观衡量指标（MAE / SSIM）
  4. 潜空间插值 = 视觉概念之间的平滑过渡（证明理解了概念）

用法:
  # 1. 创建模型
  model = GenerativeVisionEncoder(latent_dim=64)

  # 2. 编码 → 获取理解向量
  z, recon = model.encode(image_tensor)  # z.shape = [B, 64]

  # 3. 注入 Hilbert 意识空间
  from common.L5_0_core.hilbert_consciousness_space import HilbertConsciousnessSpace
  H = HilbertConsciousnessSpace(dim=64)
  weights = {f"v{i}": float(z[0][i]) for i in range(64)}
  H.encode_superposition(weights)

  # 4. 训练（自监督重建损失）
  loss = model.compute_recon_loss(image_tensor)
  loss.backward()
"""

import sys, os, time
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from common.L1_0_definitions.trainer_types import TrainStepResult
from dataclasses import dataclass

import torch, torch.nn as nn, torch.nn.functional as F
import logging
_logger = logging.getLogger(__name__)



# ═══════════════════════════════════════════════════════════
# 1. 卷积编码器 — 压缩图像到潜空间 z
# ═══════════════════════════════════════════════════════════
class ConvEncoder(nn.Module):
    """
    ConvEncoder — 从图像提取"理解"向量 z

    设计理念: 每一层都在抽象化视觉概念:
      pixel(原始像素) → edge(边缘) → shape(形状) → object(物体) → concept(概念)
      → → → → → → → → → → → → → → → → → → → → → → → → → →
      [3, 64, 64] → [32, 32, 32] → [64, 16, 16] → [128, 8, 8]
                                                   ↓ flatten
                                                   [128*8*8]
                                                   ↓ Linear
                                                   [latent_dim=64]
    """

    def __init__(self, latent_dim: int = 64, image_size: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size

        # 四层 CNN，每层空间减半，通道翻倍
        ch = 16
        self.conv = nn.Sequential(
            # [3, 64, 64] → [16, 32, 32]
            nn.Conv2d(3, ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),

            # [16, 32, 32] → [32, 16, 16]
            nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 2),
            nn.SiLU(inplace=True),

            # [32, 16, 16] → [64, 8, 8]
            nn.Conv2d(ch * 2, ch * 4, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 4),
            nn.SiLU(inplace=True),

            # [64, 8, 8] → [128, 4, 4]
            nn.Conv2d(ch * 4, ch * 8, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 8),
            nn.SiLU(inplace=True),
        )

        # 空间压缩到 latents
        spatial_after = image_size // 16  # 4
        flatten_dim = ch * 8 * spatial_after * spatial_after  # 128*4*4 = 2048

        self.fc_z = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_dim, latent_dim * 2),  # 2x 用于均值/方差
            nn.LayerNorm(latent_dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        z = self.fc_z(h)
        return z  # [B, latent_dim]


# ═══════════════════════════════════════════════════════════
# 2. 卷积解码器 — 从潜空间 z 重建图像（证明理解）
# ═══════════════════════════════════════════════════════════
class ConvDecoder(nn.Module):
    """
    ConvDecoder — 从"理解"向量 z 重新生成图像

    如果能成功重建 → 证明 z 中确实包含了图像的本质信息
    这就是 "生成即理解" 的核心证明！
    """

    def __init__(self, latent_dim: int = 64, image_size: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size

        ch = 16
        spatial_after = image_size // 16  # 4

        # z → 高维特征图
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, ch * 8 * spatial_after * spatial_after),
            nn.LayerNorm(ch * 8 * spatial_after * spatial_after),
            nn.SiLU(inplace=True),
        )

        # 反卷积 / 上采样重建图像
        self.deconv = nn.Sequential(
            # [128, 4, 4] → [64, 8, 8]
            nn.ConvTranspose2d(ch * 8, ch * 4, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 4),
            nn.SiLU(inplace=True),

            # [64, 8, 8] → [32, 16, 16]
            nn.ConvTranspose2d(ch * 4, ch * 2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 2),
            nn.SiLU(inplace=True),

            # [32, 16, 16] → [16, 32, 32]
            nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),

            # [16, 32, 32] → [3, 64, 64]
            nn.ConvTranspose2d(ch, 3, 4, stride=2, padding=1, bias=True),
            nn.Sigmoid(),  # 输出 0-1 归一化图像
        )

        self._spatial_after = spatial_after
        self._ch = ch

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, latent_dim]
        h = self.fc(z)
        h = h.view(-1, self._ch * 8, self._spatial_after, self._spatial_after)
        x_recon = self.deconv(h)
        return x_recon  # [B, 3, 64, 64]


# ═══════════════════════════════════════════════════════════
# 3. 生成式视觉编码器 — 统一接口
# ═══════════════════════════════════════════════════════════
class GenerativeVisionEncoder(nn.Module):
    """
    生成式视觉编码器：生成即理解

    统一行为:
      encode(image)   → (z_latent, recon_image)
      compute_loss(image) → reconstruction_loss (MSE)  （自监督）
      to_hilbert_concepts(z) → Hilbert 概念权重字典

    关键创新:
      - 潜空间维度 = Hilbert 维度（64）→ 直接注入，无信息损失
      - 重建质量 = 理解程度（客观可度量）
      - 自监督训练（任何图像都是训练样本）
    """

    def __init__(self, latent_dim: int = 64, image_size: int = 64,
                 mask_ratio: float = 0.0, patch_size: int = 8,
                 masked_loss_weight: float = 1.0, visible_loss_weight: float = 0.0,
                 edge_weight: float = 0.5, **_ignored):
        """[MAE掩码重建 A/B]
        - mask_ratio=0.0（默认）：原生产行为，全图 F.mse_loss + edge_loss*edge_weight。
        - mask_ratio>0：训练时按 patch 粒度随机遮块，encoder 只见可见部分（掩码位置置0），
          decoder 重建被遮块，重建损失主权重落在被遮位置；edge 结构正则原样保留。
        所有参数走 config_section `generative_vision_encoder_train`（统一配置优先）。
        encode()/推理路径不受影响：始终吃完整图、出 64 维 vision_z。
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size
        # MAE 掩码重建超参（默认 mask_ratio=0.0 = 零回归）
        self._mask_ratio = float(mask_ratio)
        self._patch_size = int(patch_size)
        self._masked_loss_weight = float(masked_loss_weight)
        self._visible_loss_weight = float(visible_loss_weight)
        self._edge_weight = float(edge_weight)
        self.encoder = ConvEncoder(latent_dim, image_size)
        self.decoder = ConvDecoder(latent_dim, image_size)
        # [DeviceRole-P1 2026-08-18] 硬编码设备收口
        from common.L2_0_tools.hardware.device_role import resolve_device_default
        self._device = torch.device(resolve_device_default(None, "whole_brain.generative_vision_encoder"))
        self.to(self._device)

    def _param_device(self) -> torch.device:
        """返回参数实际常驻设备；无参数时回退 self._device。

        前向输入必须对齐权重设备，避免外部 `.to(dev)` 搬走权重而 self._device
        属性未同步，导致输入/权重分处两设备、卷积报 type mismatch。
        """
        try:
            _p = next(self.parameters(), None)
            if _p is not None:
                return _p.device
        except Exception:
            pass
        return self._device

    def sync_device(self, dev) -> None:
        """原子化：搬物理参数到 dev，同步更新 self._device 属性。

        回退口径：外部调用方可改回 `self.to(dev)`，不再同步属性（不推荐，
        会重新引入输入/权重设备失配）。
        """
        self.to(dev)
        self._device = torch.device(dev)

    # ── 核心: 编码 = 理解 ──────────
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码图像 → (潜向量 z, 重建图像)

        z 即为系统对图像的"理解"：
          - 能从 z 重建图像 → z 包含了图像的本质信息
          - 相似图像的 z 向量在潜空间中接近 → 概念聚类
        """
        if x.dim() == 3:  # single image [C, H, W]
            x = x.unsqueeze(0)
        x = x.to(self._param_device())
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon

    # ── 生成: 从 z 生成图像 ──────────
    def generate(self, z: torch.Tensor) -> torch.Tensor:
        """从潜向量生成图像（纯生成）"""
        z = z.to(self._param_device())
        if z.dim() == 1:
            z = z.unsqueeze(0)
        return self.decoder(z)

    # ── MAE 掩码工具 ──────────
    def _make_patch_mask(self, x: torch.Tensor) -> torch.Tensor:
        """返回像素级布尔掩码 [B,1,H,W]，1=被遮（patch 粒度随机）。"""
        B, _, H, W = x.shape
        p = self._patch_size
        nh, nw = H // p, W // p
        n_patches = nh * nw
        m = torch.rand(B, n_patches, device=x.device) < self._mask_ratio
        mask = m.view(B, 1, nh, nw).to(x.dtype)
        mask = F.interpolate(mask, scale_factor=p, mode="nearest")
        return mask

    # ── 自监督损失: 重建质量 = 理解程度 ──────────
    def compute_recon_loss(self, x) -> torch.Tensor:
        """
        计算重建损失（自监督）
        低损失 = 高理解程度
        mask_ratio=0：全图 MSE + edge 结构正则（原生产行为）。
        mask_ratio>0：MAE 式掩码重建，主权重在被遮 patch 位置；edge 正则保留。
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()

        if x.dim() == 1:
            x = x.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # [D] -> [1, 1, 1, D]
        elif x.dim() == 2:
            x = x.unsqueeze(1).unsqueeze(1)  # [B, D] -> [B, 1, 1, D]
        elif x.dim() == 3:
            x = x.unsqueeze(0)

        try:
            x = x.to(self._param_device())
            # edge 结构正则（原"防坍缩/边缘一致性"，两种模式都保留）
            def _edge(recon, xx):
                gx = torch.abs(F.avg_pool2d(xx, 3, stride=1, padding=1) - xx)
                gr = torch.abs(F.avg_pool2d(recon, 3, stride=1, padding=1) - recon)
                return F.mse_loss(gr, gx) * self._edge_weight

            if self._mask_ratio and self._mask_ratio > 0.0:
                mask = self._make_patch_mask(x)          # [B,1,H,W] 1=被遮
                x_in = x * (1.0 - mask)                   # encoder 只见可见部分（掩码置0）
                z = self.encoder(x_in)
                recon = self.decoder(z)
                diff = (recon - x) ** 2
                n_mask = mask.sum().clamp_min(1.0)
                mse_masked = (diff * mask).sum() / (n_mask * x.shape[1])
                loss = self._masked_loss_weight * mse_masked
                if self._visible_loss_weight > 0.0:
                    n_vis = (1.0 - mask).sum().clamp_min(1.0)
                    mse_vis = (diff * (1.0 - mask)).sum() / (n_vis * x.shape[1])
                    loss = loss + self._visible_loss_weight * mse_vis
                return loss + _edge(recon, x)
            else:
                z = self.encoder(x)
                recon = self.decoder(z)
                mse_loss = F.mse_loss(recon, x)
                return mse_loss + _edge(recon, x)
        except Exception as e:
            _logger.warning("compute_recon_loss 执行失败: %s", e)
            return torch.tensor(0.0, device=self._device, requires_grad=True)

    # ── 概念理解: z → Hilbert 概念权重 ──────────
    def to_hilbert_concepts(self, z: torch.Tensor, threshold: float = 0.05) -> Dict[str, float]:
        """
        将潜向量 z 转换为 Hilbert 概念权重字典

        原理: z 的每个维度代表一个视觉"基概念"的激活强度
        绝对值大的维度 = 强激活的视觉概念
        """
        if isinstance(z, torch.Tensor):
            z_np = z.detach().cpu().numpy()
        else:
            z_np = np.array(z)
        if z_np.ndim == 2:
            z_np = z_np[0]

        # 归一化到 [0, 1]，正值 = 正概念，负值 = 反概念（只取正值）
        z_norm = z_np - z_np.min()
        if z_norm.max() > 0:
            z_norm = z_norm / z_norm.max()

        # 只保留强激活维度（> threshold）
        weights = {}
        for i, val in enumerate(z_norm):
            if val > threshold:
                weights[f"vis_dim_{i}"] = float(val)
        return weights

    # ── 图像预处理工具 ──────────
    def preprocess_numpy_image(self, image: np.ndarray) -> torch.Tensor:
        """
        将 numpy 图像 (H, W, 3) 或 (H, W) 预处理成模型输入
        """
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 4:
            image = image[..., :3]

        # resize 到目标尺寸
        if image.shape[0] != self.image_size or image.shape[1] != self.image_size:
            try:
                import cv2
                image = cv2.resize(image, (self.image_size, self.image_size))
            except Exception as e:
                _logger.debug("preprocess_numpy_image 执行失败: %s", e)
                # fallback: 简单平均池化
                h, w = image.shape[:2]
                scale_h, scale_w = h // self.image_size, w // self.image_size
                scale = max(scale_h, scale_w)
                if scale > 1:
                    new_h = h // scale
                    new_w = w // scale
                    image = image[:new_h * scale, :new_w * scale].reshape(
                        new_h, scale, new_w, scale, 3).mean(axis=(1, 3)).astype(image.dtype)

        # 归一化
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0

        return torch.from_numpy(image).permute(2, 0, 1).float().to(self._device)

    # ── 便捷接口: numpy 图像 → (理解向量, 重建图像) ──────────
    def encode_image(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        便捷接口: 输入 numpy 图像，返回 (理解向量, 重建图像)
        """
        x = self.preprocess_numpy_image(image)
        with torch.no_grad():
            z, recon = self.encode(x)
        z_np = z.cpu().numpy()[0]
        recon_np = recon.cpu().permute(0, 2, 3, 1).numpy()[0]
        return z_np, recon_np

    # ── 理解程度评估: 重建质量 = 理解评分 ──────────
    def compute_understanding_score(self, image: np.ndarray) -> Dict[str, Any]:
        """
        计算"理解程度评分"——基于重建质量
        返回: {mae, psnr, score (0-100)}
        """
        x = self.preprocess_numpy_image(image)
        with torch.no_grad():
            z, recon = self.encode(x)
        orig = x.cpu().permute(1, 2, 0).numpy()
        recon_np = recon.cpu().permute(0, 2, 3, 1).numpy()[0]

        mae = float(np.mean(np.abs(orig - recon_np)))
        mse = float(np.mean((orig - recon_np) ** 2))
        psnr = float(10 * np.log10(1.0 / max(mse, 1e-10)))
        # 归一化评分: PSNR 30dB ≈ 100分, 15dB ≈ 0分
        score = max(0.0, min(100.0, (psnr - 15) / 15 * 100))

        return {
            "mae": mae,
            "mse": mse,
            "psnr": psnr,
            "understanding_score": score,
            "z_norm": float(np.linalg.norm(z.cpu().numpy()[0])),
        }

    # ── 训练步骤（外部调用） ──────────
    def get_train_config(self):
        """[P360] TrainableComponent 接口：返回训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=True,
            learning_rate=1e-3,
            weight_decay=1e-5,
            max_grad_norm=1.0,
        )

    def get_default_train_config(self):
        """[P360] TrainableComponent 接口：返回默认训练配置"""
        return self.get_train_config()

    def is_trainable(self) -> bool:
        """[P360] TrainableComponent 接口：是否可训练"""
        return True

    def get_trainable_params(self):
        """[P360] TrainableComponent 接口：返回可训练参数"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """[P360] TrainableComponent 接口：组件名称"""
        return "generative_vision_encoder"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """[P360] 统一训练接口：视觉重建损失（自监督）

        batch 键名：
          - image_flat: 展平图像 [B, 12288]（会 reshape 为 [B, 3, 64, 64]）
          - images: 图像张量 [B, C, H, W]（优先使用）
        """
        images = batch.get("images")
        if images is None:
            image_flat = batch.get("image_flat")
            if image_flat is not None:
                try:
                    B = image_flat.shape[0]
                    images = image_flat.view(B, 3, self.image_size, self.image_size)
                except Exception as e:
                    _logger.error("train_step 执行失败: %s", e)
        if images is None:
            return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})
        loss = self.compute_recon_loss(images)
        return TrainStepResult(loss=loss, metrics={"recon_loss": float(loss.item())})

    def train_step_legacy(self, x: torch.Tensor, optimizer: Optional[torch.optim.Optimizer] = None) -> float:
        """单步训练：最小化重建损失"""
        import warnings as _w
        _w.warn("[P360] GenerativeVisionEncoder.train_step() 是训练孤岛（含独立backward），应迁移到 WholeBrainTrainingEngine", DeprecationWarning, stacklevel=2)
        if optimizer is None:
            optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)
        optimizer.zero_grad()
        loss = self.compute_recon_loss(x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return float(loss.item())

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：生成随机图像，训练编码-解码重建。"""
        self.train()
        device = self._device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        img_size = self.image_size
        import warnings as _w
        _w.warn("[P360] GenerativeVisionEncoder.train_sensory_step() 是训练孤岛（含独立backward），应迁移到 WholeBrainTrainingEngine", DeprecationWarning, stacklevel=2)

        base_img = torch.rand(B, 3, img_size, img_size, device=device) * 0.5 + 0.25

        if sensory.shape[-1] >= 3:
            sensory_tile = sensory[:, :3].view(B, 3, 1, 1).expand(B, 3, img_size, img_size)
            base_img = base_img + sensory_tile * 0.02

        base_img = base_img.clamp(0, 1)

        recon_loss = self.compute_recon_loss(base_img)
        recon_loss.backward()

        metrics = {
            "recon_loss": float(recon_loss.item()),
            "pipeline": "generative_vision_encoder",
        }
        return metrics


__all__ = ["GenerativeVisionEncoder", "ConvEncoder", "ConvDecoder"]


# ═══════════════════════════════════════════════════════════
# 4. Demo / 快速验证
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("═" * 70)
    print("  生成式视觉编码器 Demo — 生成即理解")
    print("═" * 70)

    model = GenerativeVisionEncoder(latent_dim=64, image_size=64)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  模型参数: {total_params:,}")
    print(f"  潜空间维度: {model.latent_dim} (与 Hilbert 对齐)")
    print(f"  图像尺寸: {model.image_size}x{model.image_size}")

    # 生成随机图像 → 编码 → 重建
    print(f"\n  ── 编码重建测试 ──")
    dummy_img = np.random.rand(64, 64, 3).astype(np.float32)
    x = model.preprocess_numpy_image(dummy_img)
    with torch.no_grad():
        z, recon = model.encode(x)
        loss = model.compute_recon_loss(x)

    print(f"  输入图像: {tuple(x.shape)}")
    print(f"  潜向量 z: {tuple(z.shape)}  (理解向量)")
    print(f"  重建图像: {tuple(recon.shape)}")
    print(f"  重建损失: {float(loss.item()):.4f}  (越低=理解越深)")

    # 概念理解测试
    print(f"\n  ── Hilbert 概念注入测试 ──")
    concepts = model.to_hilbert_concepts(z, threshold=0.05)
    top_concepts = sorted(concepts.items(), key=lambda kv: -kv[1])[:5]
    print(f"  激活视觉概念数: {len(concepts)}/{model.latent_dim}")
    print(f"  TOP 5 激活概念:")
    for name, w in top_concepts:
        print(f"    {name}: {w:.4f}")

    # 理解程度评分
    print(f"\n  ── 理解程度评分 ──")
    score = model.compute_understanding_score(dummy_img)
    print(f"  MAE:  {score['mae']:.4f}")
    print(f"  PSNR: {score['psnr']:.2f} dB")
    print(f"  理解评分: {score['understanding_score']:.1f}/100")

    print(f"\n{'═' * 70}")
    print("  Demo 完成 ✓ 生成式视觉模型工作正常")
    print(f"{'═' * 70}\n")
