# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
统一世界模型 - 四层融合架构

整合光流、物理、扩散、循环四种预测机制
"""

import numpy as np
import torch
from typing import Optional, Any, Dict

from ..core.base_model import BaseWorldModel
from ..core.types import (
    WorldModelConfig,
    WorldModelState,
    WorldModelPrediction,
    WorldModelObservation
)
import logging
_logger = logging.getLogger(__name__)


class UnifiedWorldModel(BaseWorldModel):
    """统一世界模型 - 四层融合架构"""
    
    def __init__(self, config: Optional[WorldModelConfig] = None):
        super().__init__(config or WorldModelConfig(model_type="unified"))
        
        self._optical_flow = None
        self._physics = None
        self._diffusion = None
        self._memory = None
        
        self._fusion_weights = {
            'backbone': 0.6,
            'physics': 0.2,
            'diffusion': 0.1,
            'memory': 0.1,
        }
        
        self._init_components()
    
    def _init_components(self):
        """初始化组件（延迟导入避免循环依赖）"""
        from ..component_set.perception.optical.flow import OpticalFlow
        from ..component_set.physics.newtonian.physics import NewtonianPhysics
        from common.L4_1_models.diffusion.sana_optimizer import FlowMatchingPredictor
        from ..component_set.cognitive_recurrent import RecurrentMemory
        
        self._optical_flow = OpticalFlow(method=self._config.optical_flow_method)
        self._physics = NewtonianPhysics(state_dim=self._config.latent_dim)
        self._diffusion = FlowMatchingPredictor(
            state_dim=self._config.latent_dim,
            flow_steps=self._config.diffusion_steps,
        )
        self._memory = RecurrentMemory(state_dim=self._config.latent_dim, hidden_size=self._config.recurrent_hidden_size)
    
    def predict(
        self,
        state: Any,
        action: Optional[Any] = None,
        horizon: int = 1
    ) -> WorldModelPrediction:
        """融合预测 — 收口到可微 torch 主干（dynamics_predictor）。

        [P0-4 2026-08-27] 与训练共用 self.predict_dynamics：训练在 train_sensory_step
        更新的权重即为推理预测主源，梯度回流直接改善推理输出；物理/扩散/循环作为辅助校正。
        """
        if isinstance(state, WorldModelState):
            state_vector = state.latent
        else:
            # [P608] 引擎消费时传入的可能是 torch 张量（含 requires_grad），
            # np.asarray 不容 requires_grad → 显式 detach().cpu().numpy()，保持输出语义不变
            if isinstance(state, torch.Tensor):
                state_vector = state.detach().cpu().numpy()
            else:
                state_vector = np.asarray(state)

        # [P608] 引擎路由喂入可能是 (B, D) 2D 张量 → flatten 成 1D 特征向量，
        # 使 len()/resize 按真实特征维对齐（否则 len(2D)=行数，导致维度错配 matmul 崩溃）。
        state_vector = np.asarray(state_vector, dtype=np.float32).flatten()
        if len(state_vector) != self._config.latent_dim:
            state_vector = self._resize_state(state_vector)
        
        if horizon == 1:
            next_state = self._fused_prediction(state_vector, action)
            trajectory = None
        else:
            trajectory = []
            current_state = state_vector.copy()
            for t in range(horizon):
                current_state = self._fused_prediction(current_state, action)
                trajectory.append(WorldModelState(
                    latent=current_state,
                    timestamp=float(t + 1),
                    confidence=0.85
                ))
            next_state = trajectory[-1].latent
        
        return WorldModelPrediction(
            next_state=next_state,
            uncertainty=0.15,
            trajectory=trajectory
        )
    
    def _fused_prediction(self, state: np.ndarray, action: Optional[Any] = None) -> np.ndarray:
        """融合预测：可微主干（dynamics_predictor）为权威，物理/扩散/循环作校正。"""
        latent = torch.from_numpy(np.asarray(state, dtype=np.float32)).float().to(self.device).unsqueeze(0)
        with torch.no_grad():
            backbone_pred = self.predict_dynamics(latent).squeeze(0).cpu().numpy()

        physics_pred = self._physics.step(state, action)
        diffusion_pred = self._diffusion.predict(state)
        memory_pred = self._memory.predict(state)
        
        physics_pred = self._resize_to_latent(physics_pred)
        diffusion_pred = self._resize_to_latent(diffusion_pred)
        memory_pred = self._resize_to_latent(memory_pred)
        backbone_pred = self._resize_to_latent(backbone_pred)
        
        fused = (
            backbone_pred * self._fusion_weights['backbone'] +
            physics_pred * self._fusion_weights['physics'] +
            diffusion_pred * self._fusion_weights['diffusion'] +
            memory_pred * self._fusion_weights['memory']
        )
        
        self._memory.update(fused)
        
        return fused
    
    def _resize_to_latent(self, state: np.ndarray) -> np.ndarray:
        """调整状态到潜在维度"""
        if len(state) < self._config.latent_dim:
            return np.pad(state, (0, self._config.latent_dim - len(state)))
        return state[:self._config.latent_dim]
    
    def update(self, observation: WorldModelObservation) -> None:
        """更新模型状态（只处理感知组件，无权威基类 update 可调用）"""
        if self._optical_flow and observation.sensor_type == "visual":
            self._optical_flow.process(observation.observation)
    
    def _resize_state(self, state: np.ndarray) -> np.ndarray:
        """调整状态维度"""
        if len(state) < self._config.latent_dim:
            return np.pad(state, (0, self._config.latent_dim - len(state)))
        return state[:self._config.latent_dim]

    def _sensory_to_obs_np(self, sensory: torch.Tensor) -> np.ndarray:
        """将感官输入转换为编码器可用的 (B, H, W, C) NumPy 观测。

        图像输入直接透传；向量输入按伪图像重建，供真实 encoder 编码。
        """
        device = self.device
        if sensory.dim() == 4 and sensory.shape[1] == 3:
            obs_tensor = sensory
        elif sensory.dim() == 3:
            obs_tensor = sensory.unsqueeze(0)
        else:
            B = sensory.shape[0]
            D = sensory.shape[-1]
            side = max(int(D ** 0.5), 16)
            if D >= side * side * 3:
                obs_tensor = sensory[:, :side * side * 3].reshape(B, 3, side, side)
            else:
                obs_tensor = torch.zeros(B, 3, 64, 64, device=device)
                use_dim = min(D, 64)
                obs_tensor[:, :, :use_dim, 0] = sensory[:, :use_dim].unsqueeze(1).expand(-1, 3, -1)
        return obs_tensor.permute(0, 2, 3, 1).contiguous().cpu().numpy()

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：真实编码 + 动力学预测 + 光流扩散辅助指标。

        不再使用随机状态序列 / 随机预测回退；全部走真实 encoder /
        dynamics_predictor / FlowMatchingPredictor。
        """
        self.train()
        device = self.device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        # 1. 真实编码：感官输入 → 潜在状态（当前观测 obs_t）
        obs_np = self._sensory_to_obs_np(sensory)
        obs_t = obs_np if obs_np.shape[0] > 1 else obs_np[0]
        latent_t = self.encode(obs_t)

        # 2. [P0-1 2026-08-27] 真实自监督目标：构造"下一观测"（水平时间平移模拟运动），
        #    编码为真实 next latent；detach 作回归目标，防止梯度从目标侧反传导致目标漂移
        obs_next_np = np.roll(obs_np, shift=2, axis=2)
        obs_next = obs_next_np if obs_next_np.shape[0] > 1 else obs_next_np[0]
        latent_next = self.encode(obs_next).detach()

        # 3. L2 归一化防尺度爆炸（对齐 Simplified 金标准）
        latent_norm = latent_t / latent_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        next_norm = latent_next / latent_next.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        # 4. 真实动力学预测 + 自监督损失（对比下一观测潜码，而非合成收缩目标）
        predicted_next = self.predict_dynamics(latent_norm)
        dynamics_loss = self.mse_loss(predicted_next, next_norm) * 0.1

        total_loss = dynamics_loss
        total_loss.backward()
        # 组件内部梯度裁剪，防止爆炸梯度污染全局 optimizer
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

        # 5. 光流扩散辅助指标：走真实 FlowMatchingPredictor
        diffusion_vel_err = 0.0
        try:
            state_1d = latent_t.detach().cpu().numpy().reshape(-1)
            diff_out = self._diffusion.train_step_with_noise(state_1d)
            diff_pred = self._diffusion.predict_velocity(state_1d)
            target = np.asarray(diff_out["target"], dtype=np.float32).reshape(-1)
            diffusion_vel_err = float(np.mean((diff_pred.reshape(-1) - target) ** 2))
        except Exception as e:
            _logger.warning("train_sensory_step 执行失败: %s", e)
            diffusion_vel_err = 0.0

        metrics = {
            "dynamics_loss": float(dynamics_loss.item()),
            "latent_norm": float(torch.norm(latent_t).item()),
            "diffusion_velocity_error": diffusion_vel_err,
            "pipeline": "unified_world_model",
        }
        return metrics