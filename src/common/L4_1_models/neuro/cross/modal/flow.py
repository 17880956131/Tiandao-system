"""XFM: Cross-modal Flow Matching (跨模态流匹配)

论文: NeuroFlow (Mai et al., CVPR 2026) §3.3

核心思想:
  不等价于标准的"噪声→数据"扩散, 而是学习两个已知分布之间的可逆连续流:
  - 正向 t=0→1: 视觉潜在 zᵥ → 神经潜在 zₙ (编码)
  - 反向 t=1→0: 神经潜在 zₙ → 视觉潜在 zᵥ (解码)

  训练: 对任意 t ∈ [0,1], 学习速度场 v_θ(z_t, t) 逼近真实流
  推断: 用ODE求解器 (Euler/RK4) 沿 dt=±ε 方向积分解码/编码

  参数效率: 相比DiT噪声→数据范式, 本模型仅需约25%参数量
"""
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

from common.L1_0_definitions.types.neuro.xfm_config_types import XFMConfig


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-torch.arange(0, half, dtype=torch.float32) * (np.log(10000) / half))
        freqs = freqs.to(t.device)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
        return emb


class FlowBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class XFM(nn.Module):
    def __init__(self, config: Optional[XFMConfig] = None):
        super().__init__()
        cfg = config or XFMConfig()
        self.cfg = cfg
        dim = cfg.latent_dim
        tdim = cfg.time_embed_dim
        hdims = cfg.hidden_dims

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(tdim),
            nn.Linear(tdim, tdim), nn.GELU(),
            nn.Linear(tdim, tdim),
        )

        layers = []
        in_dim = dim + tdim
        for hdim in hdims:
            layers.append(FlowBlock(in_dim, hdim, cfg.dropout))
            in_dim = hdim
        self.flow_blocks = nn.ModuleList(layers)
        self.velocity_head = nn.Linear(hdims[-1], dim)

    def velocity(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        if t_emb.dim() != z_t.dim():
            t_emb = t_emb.view(t_emb.size(0), -1)
        h = torch.cat([z_t, t_emb], dim=-1)
        for block in self.flow_blocks:
            h = block(h)
        return self.velocity_head(h)

    def _ode_step_euler(self, z_t: torch.Tensor, t: float, dt: float) -> torch.Tensor:
        t_tensor = torch.full((z_t.size(0), 1), t, device=z_t.device)
        v = self.velocity(z_t, t_tensor)
        return z_t + dt * torch.clamp(v, -self.cfg.velocity_clip, self.cfg.velocity_clip)

    def _ode_solve(self, z_start: torch.Tensor, t_start: float, t_end: float,
                   steps: int) -> torch.Tensor:
        z = z_start
        dt = (t_end - t_start) / steps
        for _ in range(steps):
            z = self._ode_step_euler(z, t_start, dt)
            t_start += dt
        return z

    def encode(self, z_vis: torch.Tensor, steps: Optional[int] = None) -> torch.Tensor:
        """视觉潜在→神经潜在 (t=0→1)"""
        n_steps = steps or self.cfg.default_steps
        return self._ode_solve(z_vis, 0.0, 1.0, n_steps)

    def decode(self, z_neuro: torch.Tensor, steps: Optional[int] = None) -> torch.Tensor:
        """神经潜在→视觉潜在 (t=1→0)"""
        n_steps = steps or self.cfg.default_steps
        return self._ode_solve(z_neuro, 1.0, 0.0, n_steps)

    def compute_flow_loss(self, z_vis: torch.Tensor, z_neuro: torch.Tensor) -> torch.Tensor:
        batch = z_vis.size(0)
        t = torch.rand(batch, 1, device=z_vis.device)

        z_t = (1 - t) * z_vis + t * z_neuro
        target_velocity = z_neuro - z_vis

        pred_velocity = self.velocity(z_t, t)
        return torch.nn.functional.mse_loss(pred_velocity, target_velocity)

    def compute_consistency_loss(self, z_vis: torch.Tensor, z_neuro: torch.Tensor,
                                 steps: int = 10) -> torch.Tensor:
        z_enc = self.encode(z_vis, steps=steps)
        z_dec = self.decode(z_enc, steps=steps)
        return torch.nn.functional.mse_loss(z_dec, z_vis)

    def forward(self, z_vis: Optional[torch.Tensor] = None,
                z_neuro: Optional[torch.Tensor] = None,
                direction: str = "both",
                steps: Optional[int] = None):
        if direction == "encode" and z_vis is not None:
            return self.encode(z_vis, steps)
        elif direction == "decode" and z_neuro is not None:
            return self.decode(z_neuro, steps)
        elif direction == "both" and z_vis is not None and z_neuro is not None:
            return self.encode(z_vis, steps), self.decode(z_neuro, steps)
        return None

    def _encode_numpy(self, z_vis_np: np.ndarray, steps: int = 50) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            z = torch.tensor(z_vis_np, dtype=torch.float32)
            return self.encode(z, steps=steps).numpy()

    def _decode_numpy(self, z_neuro_np: np.ndarray, steps: int = 50) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            z = torch.tensor(z_neuro_np, dtype=torch.float32)
            return self.decode(z, steps=steps).numpy()

    def get_latent_dim(self) -> int:
        return self.cfg.latent_dim
