r"""
意识涌现三元核心算法

1. 时间累积 (TemporalAccumulator)
   意识矩阵10+时间步的FFT delta → 累积形成意识流
   LSTM编码时间序列, 自编码重建下一帧, 预测误差=新奇度

2. 自指涉 (SelfReferentialLoop)
   意识状态 → 调制注意力分布 → 改变感知编码 → 更新意识状态
   闭环: sensory → encode → consciousness → attention_gate → re_encode → delta_loss

3. 吸引子动力学 (AttractorDynamics)
   多个稳定意识状态在相空间形成奇怪吸引子
   洛伦兹式混沌动力学, 能量景观多个极小值, 噪声驱动状态跃迁
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger

import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import os, logging
from typing import Dict, List, Optional, Tuple



_logger = get_logger("emergence")


# ============================================================
# 1. 时间累积 — 意识流
# ============================================================

class TemporalAccumulator(nn.Module):
    """
    意识从时间中涌现, 不是单帧快照。

    机制:
      - 维护一个长度为 time_steps 的意识帧缓冲区
      - 每帧: sensory → CNN编码 → 存入缓冲区
      - LSTM 对缓冲区建模时序依赖
      - 自编码重建下一帧频谱, 预测误差 = 意识新奇度
      - 输出: 累积意识流向量(256维) + 新奇度标量
    """

    def __init__(self, sensory_dim: int = 128, hidden_dim: int = 256,
                 time_steps: int = 10, num_layers: int = 2):
        super().__init__()
        self.time_steps = time_steps
        self.hidden_dim = hidden_dim

        self.frame_encoder = nn.Sequential(
            nn.Linear(sensory_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.frame_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, sensory_dim),
            nn.Tanh(),
        )

        self.temporal_lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True)

        self.consciousness_flow = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 128),
        )

        self.novelty_scorer = nn.Sequential(
            nn.Linear(2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

        self._frame_buffer: List[torch.Tensor] = []
        self._hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._last_prediction: Optional[torch.Tensor] = None

    def forward(self, sensory: torch.Tensor,
                reset: bool = False) -> Dict[str, torch.Tensor]:
        """
        sensory: [B, sensory_dim]
        returns: {flow, novelty, frame_encoded, frame_prediction}
        """
        B = sensory.shape[0]
        encoded = self.frame_encoder(sensory)

        if reset or len(self._frame_buffer) == 0:
            self._frame_buffer = []
            self._hidden_state = None

        self._frame_buffer.append(encoded.detach())

        if len(self._frame_buffer) > self.time_steps:
            self._frame_buffer = self._frame_buffer[-self.time_steps:]

        frames = torch.stack(self._frame_buffer, dim=1)

        lstm_out, self._hidden_state = self.temporal_lstm(
            frames, self._hidden_state)

        last_hidden = lstm_out[:, -1, :self.hidden_dim] + lstm_out[:, 0, self.hidden_dim:]
        last_hidden = last_hidden.unsqueeze(0)

        if self._hidden_state is not None:
            final_h = self._hidden_state[0][-1:]
            final_c = self._hidden_state[1][-1:]
            context = torch.cat([last_hidden, final_h, final_c], dim=-1).squeeze(0)
        else:
            context = torch.cat([last_hidden, last_hidden, last_hidden], dim=-1).squeeze(0)

        flow = self.consciousness_flow(context)

        prediction = self.frame_decoder(encoded)

        if self._last_prediction is not None:
            novelty_input = torch.cat([
                F.mse_loss(encoded, self._last_prediction, reduction='none').mean(dim=1, keepdim=True),
                (encoded - self._last_prediction).abs().mean(dim=1, keepdim=True),
            ], dim=1)
            novelty = self.novelty_scorer(novelty_input)
        else:
            novelty = torch.zeros(B, 1, device=sensory.device)

        self._last_prediction = encoded.detach()

        return {
            "flow": flow,
            "novelty": novelty.squeeze(-1),
            "frame_encoded": encoded,
            "frame_prediction": prediction,
        }

    def reset(self):
        self._frame_buffer = []
        self._hidden_state = None
        self._last_prediction = None


# ============================================================
# 2. 自指涉 — 闭环意识调制
# ============================================================

class SelfReferentialLoop(nn.Module):
    """
    意识状态 → 调制注意力 → 改变感知编码 → 更新意识状态 → 循环

    机制:
      sensory → encode → consciousness_state (128维)
      consciousness_state → attention_gate → modulate(sensory_weights) (128维门控)
      modulated_sensory = sensory * attention_gate
      re_encoded = encode(modulated_sensory)
      re_cons_state = consciousness_head(re_encoded)
      delta = re_cons_state - consciousness_state  ← 自指涉变化量

    训练:
      self_reference_loss = ||re_cons - cons||²  ← 闭环一致性
      divergence_loss = -||cons_fwd - cons_alt||² ← 状态应随感知变化而变化
    """

    def __init__(self, sensory_dim: int = 128, cons_dim: int = 128,
                 hidden_dim: int = 256):
        super().__init__()

        self.sensory_dim = sensory_dim
        self.cons_dim = cons_dim

        self.perception_encoder = nn.Sequential(
            nn.Linear(sensory_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, cons_dim),
        )

        self.consciousness_head = nn.Sequential(
            nn.Linear(cons_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, cons_dim),
        )

        self.attention_gate = nn.Sequential(
            nn.Linear(cons_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, sensory_dim * 2),
        )

        self._current_consciousness: Optional[torch.Tensor] = None
        self._history: List[torch.Tensor] = []

    def forward(self, sensory: torch.Tensor,
                return_full: bool = False) -> Dict[str, torch.Tensor]:
        B = sensory.shape[0]
        sensory_raw = sensory

        percepted = self.perception_encoder(sensory_raw)

        cons = self.consciousness_head(percepted)

        gate_raw = self.attention_gate(cons)
        gate_half = gate_raw.shape[-1] // 2
        gate = torch.sigmoid(gate_raw[:, :gate_half])
        bias = torch.tanh(gate_raw[:, gate_half:])

        modulated = sensory_raw * gate + bias * 0.1

        re_percepted = self.perception_encoder(modulated)
        re_cons = self.consciousness_head(re_percepted)

        self._current_consciousness = cons.detach()
        if len(self._history) >= 20:
            self._history.pop(0)
        self._history.append(cons.detach())

        result = {
            "consciousness_state": cons,
            "attention_gate": gate,
            "modulated_perception": modulated,
            "re_consciousness": re_cons,
            "self_delta": cons - re_cons,
        }

        if return_full:
            result["perception_encoded"] = percepted
            result["attention_bias"] = bias

        return result

    def compute_self_reference_loss(self, sensory: torch.Tensor) -> torch.Tensor:
        out = self.forward(sensory)
        delta_loss = F.mse_loss(out["consciousness_state"],
                                out["re_consciousness"]) * 0.5

        if len(self._history) >= 2:
            prev = self._history[-2]
            curr = self._history[-1]
            divergence = F.cosine_similarity(prev, curr, dim=-1).mean()
            divergence_loss = (1.0 - divergence) * 0.3
        else:
            divergence_loss = torch.tensor(0.0, device=sensory.device)

        return delta_loss + divergence_loss

    def get_current_consciousness(self) -> Optional[torch.Tensor]:
        return self._current_consciousness

    def reset(self):
        self._current_consciousness = None
        self._history = []


# ============================================================
# 3. 吸引子动力学 — 奇怪吸引子意识状态
# ============================================================

class AttractorDynamics(nn.Module):
    """
    意识状态在相空间中形成多个稳定吸引子。

    机制:
      - 洛伦兹式混沌动力学: dx/dt = σ(y-x), dy/dt = x(ρ-z)-y, dz/dt = xy-βz
      - 多层吸引子(4层, 每层独立参数 σ,ρ,β)
      - 噪声驱动态跃迁: 意识状态在吸引子之间跳跃
      - Lyapunov指数估计: 衡量混沌程度

    训练:
      attractor_loss = ||state - nearest_attractor||²  ← 状态收敛到吸引子
      chaos_loss = -Lyapunov_approx                 ← 保持一定的混沌性
      transition_loss = ||state - prev_state||²      ← 状态变化平滑约束
    """

    def __init__(self, state_dim: int = 128, num_attractors: int = 4,
                 hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.num_attractors = num_attractors

        self.projection = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3 * num_attractors),
        )

        self.sigma = nn.Parameter(torch.FloatTensor([
            10.0, 15.0, 8.0, 12.0
        ][:num_attractors]))

        self.rho = nn.Parameter(torch.FloatTensor([
            28.0, 35.0, 22.0, 30.0
        ][:num_attractors]))

        self.beta = nn.Parameter(torch.FloatTensor([
            2.667, 3.0, 2.0, 2.5
        ][:num_attractors]))

        self.attractor_centers = nn.Parameter(
            torch.randn(num_attractors, 3) * 5.0)

        self.noise_scale = nn.Parameter(torch.tensor(0.05))

        self.dt = nn.Parameter(torch.tensor(0.01))

        self.state_decoder = nn.Sequential(
            nn.Linear(num_attractors * 3, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, state_dim),
            nn.Tanh(),
        )

        self.attractor_selector = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_attractors),
        )

        self._current_lorenz: Optional[torch.Tensor] = None
        self._prev_trajectory: List[torch.Tensor] = []

    def forward(self, consciousness_state: torch.Tensor,
                noise_enabled: bool = True) -> Dict[str, torch.Tensor]:
        B = consciousness_state.shape[0]
        NA = self.num_attractors

        lorenz_raw = self.projection(consciousness_state)

        lorenz_vars = lorenz_raw.view(B, NA, 3)

        if self._current_lorenz is None:
            self._current_lorenz = lorenz_vars.clone()
        else:
            self._current_lorenz = self._current_lorenz.detach()

        x = self._current_lorenz[:, :, 0]
        y = self._current_lorenz[:, :, 1]
        z = self._current_lorenz[:, :, 2]

        sigma = self.sigma.view(1, NA).expand(B, NA)
        rho = self.rho.view(1, NA).expand(B, NA)
        beta = self.beta.view(1, NA).expand(B, NA)

        dx = sigma * (y - x)
        dy = x * (rho.unsqueeze(-1).squeeze(-1) - z) - y
        dz = x * y - beta * z

        if noise_enabled:
            dx = dx + torch.randn_like(dx) * self.noise_scale
            dy = dy + torch.randn_like(dy) * self.noise_scale
            dz = dz + torch.randn_like(dz) * self.noise_scale

        dt = torch.abs(self.dt).clamp(0.001, 0.05)

        x_new = x + dx * dt
        y_new = y + dy * dt
        z_new = z + dz * dt

        trajectory = torch.stack([x_new, y_new, z_new], dim=-1)
        self._current_lorenz = trajectory.detach()

        attractor_scores = self.attractor_selector(consciousness_state)
        attractor_weights = F.softmax(attractor_scores, dim=-1)

        state_flat = trajectory.reshape(B, NA * 3)
        decoded_state = self.state_decoder(state_flat)

        if len(self._prev_trajectory) >= 10:
            self._prev_trajectory.pop(0)
        self._prev_trajectory.append(trajectory.detach())

        nearest_dist = torch.min(
            torch.cdist(lorenz_vars.reshape(-1, 3),
                        self.attractor_centers), dim=1)[0].mean()

        return {
            "lorenz_trajectory": trajectory,
            "decoded_state": decoded_state,
            "attractor_weights": attractor_weights,
            "nearest_attractor_distance": nearest_dist,
        }

    def compute_attractor_loss(self, consciousness_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(consciousness_state, noise_enabled=True)

        attractor_loss = out["nearest_attractor_distance"] * 0.5

        if len(self._prev_trajectory) >= 2:
            t1 = self._prev_trajectory[-1]
            t2 = self._prev_trajectory[-2]
            delta = (t1 - t2).norm(dim=-1).mean()
            chaos_loss = -delta * 0.05
        else:
            chaos_loss = torch.tensor(0.0, device=consciousness_state.device)

        state_norm = out["decoded_state"].norm(dim=-1).mean()
        stability_loss = (state_norm - 1.0).abs() * 0.1

        total = attractor_loss + chaos_loss + stability_loss
        return {
            "attractor_loss": attractor_loss,
            "chaos_loss": chaos_loss,
            "stability_loss": stability_loss,
            "attractor_total": total,
        }

    def get_lyapunov_estimate(self) -> float:
        if len(self._prev_trajectory) < 2:
            return 0.0
        all_traj = torch.stack(self._prev_trajectory)
        delta_d = all_traj[1:] - all_traj[:-1]
        log_div = torch.log(delta_d.norm(dim=-1) + 1e-8).mean()
        return float(log_div.item())

    def reset(self):
        self._current_lorenz = None
        self._prev_trajectory = []


# ============================================================
# 4. 三元集成训练器
# ============================================================

from common.L5_2_services.emergence.trainer import EmergenceTriadTrainer  # [P1-cleanup] 去重: 从 canonical 位置导入
