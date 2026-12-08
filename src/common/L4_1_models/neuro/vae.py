"""NeuroVAE: 神经活动变分自编码器
论文: NeuroFlow (Mai et al., CVPR 2026) §3.2

架构:
  fMRI Encoder: 体素 → MLP投影 → Transformer(因果注意力) → μ, logσ²
  Decoder: zₙ → fMRI重建
  Visual Alignment: zₙ 须能预测 CLIP 视觉嵌入 (语义一致性约束)

loss = L_recon(fMRI, fMRÎ) + β·KL(μ,σ) + γ·L_visual(zₙ, zᵥ)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

from common.L1_0_definitions.types.neuro.neuro_vae_types import NeuroVAEConfig


class NeuroVAE(nn.Module):
    def __init__(self, config: Optional[NeuroVAEConfig] = None):
        super().__init__()
        cfg = config or NeuroVAEConfig()
        self.cfg = cfg
        self.voxel_dim = cfg.voxel_dim
        self.hidden_dim = cfg.hidden_dim
        self.latent_dim = cfg.latent_dim

        self.voxel_proj = nn.Sequential(
            nn.Linear(cfg.voxel_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim, nhead=cfg.transformer_heads,
            dim_feedforward=cfg.hidden_dim * 2, dropout=cfg.transformer_dropout,
            activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.transformer_depth)

        self.mu_head = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        self.logvar_head = nn.Linear(cfg.hidden_dim, cfg.latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.voxel_dim),
        )

        if cfg.use_visual_alignment:
            self.visual_predictor = nn.Sequential(
                nn.Linear(cfg.latent_dim, cfg.hidden_dim // 2),
                nn.LayerNorm(cfg.hidden_dim // 2),
                nn.GELU(),
                nn.Linear(cfg.hidden_dim // 2, cfg.visual_dim),
            )

    def encode(self, x_voxel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.voxel_proj(x_voxel)
        h = self.transformer(h.unsqueeze(1)).squeeze(1)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        return mu, logvar, h

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def predict_visual(self, z: torch.Tensor) -> Optional[torch.Tensor]:
        if self.cfg.use_visual_alignment:
            return self.visual_predictor(z)
        return None

    def forward(self, x_voxel: torch.Tensor, return_all: bool = False):
        mu, logvar, _ = self.encode(x_voxel)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        if return_all:
            visual_pred = self.predict_visual(z)
            return recon, mu, logvar, z, visual_pred
        return recon, mu, logvar

    def forward_deterministic(self, x_voxel: torch.Tensor) -> torch.Tensor:
        mu, _, _ = self.encode(x_voxel)
        return self.decode(mu)

    def compute_loss(self, x_voxel: torch.Tensor, visual_gt: Optional[torch.Tensor] = None):
        recon, mu, logvar, z, visual_pred = self.forward(x_voxel, return_all=True)

        recon_loss = F.mse_loss(recon, x_voxel)

        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss * self.cfg.kl_beta

        total_loss = recon_loss + kl_loss

        visual_loss = torch.tensor(0.0, device=x_voxel.device)
        if visual_pred is not None and visual_gt is not None:
            visual_loss = F.mse_loss(visual_pred, visual_gt)
            total_loss = total_loss + self.cfg.visual_gamma * visual_loss

        latent_stats = {
            "mu_norm": float(mu.norm(dim=-1).mean().item()),
            "logvar_mean": float(logvar.mean().item()),
        }

        return total_loss.mean(), {
            "recon_loss": recon_loss.detach().item(),
            "kl_loss": kl_loss.detach().item(),
            "visual_loss": visual_loss.detach().item(),
            "z": z.detach(),
            "mu": mu.detach(),
            "logvar": logvar.detach(),
            "latent_stats": latent_stats,
        }

    def _encode_numpy(self, x_voxel_np: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(x_voxel_np, dtype=torch.float32)
            mu, _, _ = self.encode(x)
            return mu.numpy()

    def _decode_numpy(self, z_np: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            z = torch.tensor(z_np, dtype=torch.float32)
            return self.decode(z).numpy()

    def get_latent_dim(self) -> int:
        return self.latent_dim
