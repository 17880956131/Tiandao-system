# -*- coding: utf-8 -*-
"""简化版世界模型 - Simplified World Model

基于LeCun团队LeWorldModel和清华大学Fast-WAM的设计思路
继承自 BaseWorldModel，复用统一的 encoder + dynamics 架构，
扩展 decoder / 历史记录 / 多步预测 / 状态管理能力。

权威实现：L4 层应通过薄壳重导出引用本模块。
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any
import time

from common.L3_0_base import BaseWorldModel
from common.L3_0_base.base.world.model import (
    WorldModelState, WorldModelObservation, WorldModelPrediction,
)


class SimplifiedWorldModel(BaseWorldModel):
    """简化版世界模型

    在 BaseWorldModel 基础上扩展：
    - decoder 解码器（潜在状态 -> 图像）
    - 历史记录（latent_history, observation_history）
    - 多步预测（predict_sequence）
    """

    def __init__(self, latent_dim: int = 128, hidden_dim: int = 256, device: str = "auto"):
        super().__init__(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            device=device,
            dynamics_hidden_layers=2,
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 24 * 24), nn.ReLU(),
            nn.Unflatten(1, (64, 24, 24)),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=8, stride=4), nn.Sigmoid()
        )
        self.recon_loss = nn.L1Loss()
        self.latent_history: List[torch.Tensor] = []
        self.observation_history: List[np.ndarray] = []
        self._current_state: Optional[WorldModelState] = None
        self.to(self.device)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def step(self, observation: np.ndarray, training: bool = True) -> Dict:
        start_time = time.time()
        latent = self.encode(observation)
        if training and len(self.latent_history) > 0:
            predicted_next = self.predict_dynamics(self.latent_history[-1])
        else:
            predicted_next = None

        self.latent_history.append(latent.detach())
        if len(self.latent_history) > 100:
            self.latent_history = self.latent_history[-50:]

        self.observation_history.append(observation)
        if len(self.observation_history) > 100:
            self.observation_history = self.observation_history[-50:]

        return {
            'latent': latent.cpu().detach().numpy(),
            'predicted_next': (
                predicted_next.cpu().detach().numpy()
                if predicted_next is not None else None
            ),
            'time': time.time() - start_time,
        }

    def _compute_train_loss(
        self,
        dynamics_loss: torch.Tensor,
        current_latent: torch.Tensor,
        current_observation: np.ndarray,
    ) -> torch.Tensor:
        reconstructed = self.decode(current_latent)
        recon_target = torch.from_numpy(current_observation).float().to(self.device)
        if recon_target.dim() == 3:
            recon_target = recon_target.permute(2, 0, 1).unsqueeze(0)
        else:
            recon_target = recon_target.permute(0, 3, 1, 2)
        reconstruction_loss = self.recon_loss(reconstructed, recon_target)
        return dynamics_loss + 0.5 * reconstruction_loss

    def predict_sequence(self, initial_observation: np.ndarray, num_steps: int = 5) -> List[Dict]:
        self.eval()
        predictions = []
        current_obs = initial_observation
        for _ in range(num_steps):
            result = self.step(current_obs, training=False)
            predictions.append(result)
            if result['predicted_next'] is not None:
                current_latent = torch.from_numpy(
                    result['predicted_next']).float().to(self.device)
                current_obs = self.decode(current_latent).cpu().detach().numpy()
                current_obs = current_obs.squeeze().transpose(1, 2, 0)
        return predictions

    def save_model(self, path: str):
        self.save_checkpoint(path, extra={
            'decoder_state_dict': self.decoder.state_dict(),
        })

    def load_model(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.dynamics_predictor.load_state_dict(checkpoint['dynamics_predictor_state_dict'])
        self.decoder.load_state_dict(checkpoint['decoder_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    def update(self, observation: Any) -> None:
        """用新观测更新当前状态

        Args:
            observation: 观测数据（WorldModelObservation 或 np.ndarray）
        """
        obs_np = (
            observation.observation
            if isinstance(observation, WorldModelObservation)
            else np.asarray(observation)
        )
        latent = self.encode(obs_np)
        ts = getattr(observation, 'timestamp', 0.0)
        conf = getattr(observation, 'confidence', 1.0)
        self._current_state = WorldModelState(
            latent=latent.cpu().detach().numpy().squeeze(),
            timestamp=ts,
            confidence=conf,
        )

    def get_state(self) -> WorldModelState:
        """获取当前状态（未更新时返回零向量状态）"""
        if self._current_state is None:
            self._current_state = WorldModelState(
                latent=np.zeros(self.latent_dim, dtype=np.float32)
            )
        return self._current_state.copy()

    def reset(self) -> None:
        """重置状态与历史记录"""
        self._current_state = WorldModelState(
            latent=np.zeros(self.latent_dim, dtype=np.float32)
        )
        self.latent_history = []
        self.observation_history = []

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：生成随机图像序列，训练编码+动力学+解码。

        Phase 9 修复：
          1. 对 latents 做 L2 归一化，防止 dynamics_predictor 输出尺度爆炸
          2. dynamics_loss 改用 Huber loss（SmoothL1Loss），对异常值更鲁棒
          3. 添加梯度裁剪（组件内部），防止爆炸梯度污染全局 optimizer
        """
        self.train()
        device = self.device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        img_size = 64

        obs_seq = []
        for i in range(3):
            base_img = torch.rand(B, 3, img_size, img_size, device=device) * 0.5 + 0.25
            shift = i * 0.1
            shifted = torch.roll(base_img, shifts=int(shift * img_size), dims=3)
            obs_seq.append(shifted.clamp(0, 1))

        latents = [self.encoder(obs) for obs in obs_seq]

        # Phase 9: 对 latents 做 L2 归一化，防止尺度爆炸
        latents_norm = []
        for lat in latents:
            norm = lat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            latents_norm.append(lat / norm)

        # Phase 9: dynamics_loss 改用 Huber loss（SmoothL1Loss）
        huber_loss = nn.SmoothL1Loss(beta=0.5)
        dynamics_loss = torch.tensor(0.0, device=device)
        for i in range(len(latents_norm) - 1):
            predicted = self.dynamics_predictor(latents_norm[i])
            dynamics_loss = dynamics_loss + huber_loss(predicted, latents_norm[i + 1].detach())
        dynamics_loss = dynamics_loss / max(1, len(latents_norm) - 1)

        decoded = self.decode(latents[-1])
        target = obs_seq[-1]
        if decoded.shape != target.shape:
            target = torch.nn.functional.interpolate(target, size=decoded.shape[2:], mode='bilinear')
        reconstruction_loss = self.recon_loss(decoded, target)

        total_loss = dynamics_loss + 0.5 * reconstruction_loss
        total_loss.backward()

        # Phase 9: 组件内部梯度裁剪，防止爆炸梯度污染全局 optimizer
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

        metrics = {
            "dynamics_loss": float(dynamics_loss.item()),
            "reconstruction_loss": float(reconstruction_loss.item()),
            "total_loss": float(total_loss.item()),
            "pipeline": "simplified_world_model",
        }
        return metrics


class LightweightWorldModel(BaseWorldModel):
    """轻量世界模型 (Lightweight World Model) - 借鉴Fast-WAM的设计思路

    在 BaseWorldModel 基础上：
    - 更轻量的 dynamics_predictor（1层隐藏层）
    - 单步状态缓存（previous_latent, previous_observation）
    - 推理模式开关（skip_future_generation）
    """

    def __init__(self, latent_dim: int = 128, hidden_dim: int = 256, device: str = "auto"):
        super().__init__(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            device=device,
            dynamics_hidden_layers=1,
        )
        self.previous_latent = None
        self.previous_observation = None
        self.skip_future_generation = False
        self.to(self.device)

    def encode(self, observation: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(observation).float().to(self.device)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        return self.encoder(tensor)

    def step(self, observation: np.ndarray, **kwargs) -> Dict:
        start_time = time.time()
        current_latent = self.encode(observation)
        next_latent = None
        if not self.skip_future_generation and self.previous_latent is not None:
            next_latent = self.predict_dynamics(self.previous_latent)
        self.previous_latent = current_latent
        self.previous_observation = observation.copy()
        return {
            'latent_state': current_latent.cpu().detach().numpy(),
            'next_latent_prediction': (
                next_latent.cpu().detach().numpy() if next_latent is not None else None
            ),
            'processing_time': time.time() - start_time,
        }

    def set_inference_mode(self, skip_future_generation: bool = True):
        """设置推理模式"""
        self.skip_future_generation = skip_future_generation
        self.eval()

    def predict(
        self,
        state: Any,
        action: Any = None,
        horizon: int = 1,
    ) -> WorldModelPrediction:
        """快速预测 — 利用 previous_latent 缓存加速单步预测

        当 skip_future_generation 为 True 或 horizon > 1 时，
        回退到基类的标准 predict。
        """
        if self.skip_future_generation or horizon > 1:
            return super().predict(state, action, horizon)

        if isinstance(state, WorldModelState):
            state_vector = state.latent
        else:
            state_vector = np.asarray(state)

        latent = torch.from_numpy(state_vector).float().to(self.device)
        if latent.dim() == 1:
            latent = latent.unsqueeze(0)

        if self.previous_latent is not None:
            predicted_next = self.predict_dynamics(self.previous_latent)
        else:
            predicted_next = self.predict_dynamics(latent)
        self.previous_latent = latent

        return WorldModelPrediction(
            next_state=predicted_next.cpu().detach().numpy().squeeze(),
            uncertainty=0.1,
        )

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:
        """自监督训练步骤：使用图像输入进行编码-解码-动力学预测训练。"""
        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        self.train()
        device = self.device
        sensory = sensory.to(device).float()

        B = sensory.shape[0] if sensory.dim() > 1 else 1

        # 构造伪图像输入 [B, 3, 64, 64]
        if sensory.dim() == 4 and sensory.shape[1] == 3:
            # 已经是图像格式
            obs_tensor = sensory
        elif sensory.dim() == 3:
            obs_tensor = sensory.unsqueeze(0)
        else:
            # 将向量 reshape 成图像
            D = sensory.shape[-1]
            side = int(D ** 0.5)
            side = max(side, 16)
            # 确保有 3 个通道
            if D >= side * side * 3:
                obs_tensor = sensory[:, :side * side * 3].reshape(B, 3, side, side)
            else:
                # 用 64x64 的随机图像，结合 sensory 作为条件
                obs_tensor = torch.randn(B, 3, 64, 64, device=device) * 0.1
                # 将 sensory 信息注入到图像中
                use_dim = min(D, 64)
                obs_tensor[:, :, :use_dim, 0] = sensory[:, :use_dim].unsqueeze(1).expand(-1, 3, -1)

        # 转为 numpy 供 encode 使用 (H, W, C) 格式
        obs_np = obs_tensor.permute(0, 2, 3, 1).cpu().numpy()

        # 1. 编码
        latent = self.encode(obs_np[0] if B == 1 else obs_np)

        # 2. 动力学预测：用当前 latent 预测下一步
        predicted_latent = self.predict_dynamics(latent)

        # 3. 解码重建
        reconstructed = self.decode(latent)

        # 4. 计算损失
        # 重建损失
        recon_target = obs_tensor
        reconstruction_loss = self.recon_loss(reconstructed, recon_target) * 0.5

        # 动力学一致性损失：预测的下一步应该接近当前状态加微小扰动
        dynamics_loss = self.mse_loss(predicted_latent, latent.detach() * 0.99) * 0.1

        total_loss = reconstruction_loss + dynamics_loss
        total_loss.backward()

        metrics = {
            "recon_loss": float(reconstruction_loss.item()),
            "dynamics_loss": float(dynamics_loss.item()),
            "latent_norm": float(torch.norm(latent).item()),
            "pipeline": "simplified_world_model",
        }
        return metrics


# [命名归一化 P0] FastWorldModel → LightweightWorldModel：权威名为轻量版，旧名保留为兼容别名
FastWorldModel = LightweightWorldModel

__all__ = ['SimplifiedWorldModel', 'LightweightWorldModel', 'FastWorldModel']
