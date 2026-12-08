# -*- coding: utf-8 -*-
"""
专门化世界模型实现

包含视觉世界模型、对齐世界模型、PDE世界模型
"""

import numpy as np
import torch
from typing import Optional, Any

from ..core.base_model import BaseWorldModel
from ..core.types import (
    WorldModelConfig,
    WorldModelState,
    WorldModelPrediction,
    WorldModelObservation
)
import logging
_logger = logging.getLogger(__name__)


# [P0-4 统一收口 2026-08-27] 全脑"推理不回流"统一收口辅助：
# 把潜状态经可微 predict_dynamics 主干预测（与训练共用同一份权重），
# 使梯度回流直接改善推理输出；numpy 前端组件仅作辅助校正。
def _backbone_predict(model, state: np.ndarray) -> np.ndarray:
    latent = torch.from_numpy(np.asarray(state, dtype=np.float32)).float().to(model.device)
    if latent.dim() == 1:
        latent = latent.unsqueeze(0)
    with torch.no_grad():
        pred = model.predict_dynamics(latent).squeeze(0).cpu().numpy()
    return pred


def _fuse_backbone_aux(backbone: np.ndarray, aux: np.ndarray, weight_backbone: float = 0.7) -> np.ndarray:
    """以可微主干为主、numpy 前端为辅的状态融合。

    收口本质是让推理复用训练时的那一份权重：backbone 权重越大会使梯度回流
    越直接地改善推理输出；numpy 前端仅作辅助校正，避免完全偏离既有行为。
    """
    backbone = np.asarray(backbone, dtype=np.float32)
    aux = np.asarray(aux, dtype=np.float32)
    n = min(len(backbone), len(aux))
    return backbone[:n] * weight_backbone + aux[:n] * (1.0 - weight_backbone)


class VisionWorldModel(BaseWorldModel):
    """[DEPRECATED P303] 视觉世界模型 - 结合视觉处理和世界模型预测

    ⚠️ 警告：此类无train_step，功能不完整，与vision_trainable_mixin.py中的
    VisionWorldModel（有train_step）重复定义。请使用vision_trainable_mixin.py版本。
    此类仅保留用于向后兼容，后续版本将移除。
    """
    
    def __init__(self, config: Optional[WorldModelConfig] = None):
        super().__init__(config or WorldModelConfig(model_type="vision"))
        
        self._vision_encoder = None
        self._optical_flow = None
        self._predictor = None
        
        self._init_components()
    
    def _init_components(self):
        """初始化视觉组件"""
        from ..component_set.perception.vision.encoder import VisionEncoderVision
        from ..component_set.perception.optical.flow import OpticalFlow
        from ..component_set.cognitive_recurrent import RecurrentMemory
        
        self._vision_encoder = VisionEncoderVision(output_dim=self._config.latent_dim)
        self._optical_flow = OpticalFlow(method="farneback")
        self._predictor = RecurrentMemory(state_dim=self._config.latent_dim)
    
    def predict(
        self,
        state: Any,
        action: Optional[Any] = None,
        horizon: int = 1
    ) -> WorldModelPrediction:
        """视觉驱动的预测"""
        if isinstance(state, WorldModelState):
            state_vector = state.latent
        else:
            state_vector = np.asarray(state)
        
        if len(state_vector) != self._config.latent_dim:
            state_vector = self._resize_state(state_vector)
        
        aux_traj = self._predictor.predict(state_vector, horizon)
        
        # [P0-4 统一收口 2026-08-27] 可微主干逐级推进（与训练共享权重），
        # numpy RecurrentMemory 仅作辅助校正，使梯度回流直接改善推理输出。
        backbone_states = []
        current = state_vector.copy()
        for _ in range(horizon):
            current = _backbone_predict(self, current)
            backbone_states.append(current)
        
        if horizon == 1:
            next_state = _fuse_backbone_aux(backbone_states[0], aux_traj)
            trajectory = None
        else:
            next_states = np.stack([
                _fuse_backbone_aux(backbone_states[i], aux_traj[i])
                for i in range(horizon)
            ])
            next_state = next_states[-1]
            trajectory = [WorldModelState(
                latent=next_states[i],
                timestamp=float(i + 1),
                confidence=0.85
            ) for i in range(horizon)]
        
        return WorldModelPrediction(
            next_state=next_state,
            uncertainty=0.15,
            trajectory=trajectory
        )
    
    def update(self, observation: WorldModelObservation) -> None:
        """使用视觉观测更新模型"""
        if observation.sensor_type != "visual" or observation.observation.ndim != 3:
            return
        
        features = self._vision_encoder.encode(observation.observation)
        self._optical_flow.process(observation.observation)
        
        combined = features
        if len(combined) > self._config.latent_dim:
            combined = combined[:self._config.latent_dim]
        elif len(combined) < self._config.latent_dim:
            combined = np.pad(combined, (0, self._config.latent_dim - len(combined)))
        
        self._predictor.update(combined)
    
    def _resize_state(self, state: np.ndarray) -> np.ndarray:
        """调整状态维度"""
        if len(state) < self._config.latent_dim:
            return np.pad(state, (0, self._config.latent_dim - len(state)))
        return state[:self._config.latent_dim]


class AlignedWorldModel(BaseWorldModel):
    """对齐世界模型 - 多模型一致性对齐"""
    
    def __init__(self, config: Optional[WorldModelConfig] = None):
        super().__init__(config or WorldModelConfig(model_type="aligned"))
        
        self._aligner = None
        self._models = {}
        
        self._init_components()
    
    def _init_components(self):
        """初始化对齐组件"""
        from ..component_set.alignment.multi.model.aligner import MultiModelAligner
        self._aligner = MultiModelAligner()
    
    def add_model(self, name: str, model) -> None:
        """添加子模型"""
        self._models[name] = model
        self._aligner.add_model(name, model)
    
    def remove_model(self, name: str) -> None:
        """移除子模型"""
        if name in self._models:
            del self._models[name]
            self._aligner.remove_model(name)
    
    def predict(
        self,
        state: Any,
        action: Optional[Any] = None,
        horizon: int = 1
    ) -> WorldModelPrediction:
        """使用对齐器进行预测"""
        if isinstance(state, WorldModelState):
            state_vector = state.latent
        else:
            state_vector = np.asarray(state)
        
        predictions = {}
        for name, model in self._models.items():
            try:
                pred = model.predict(state_vector, action, horizon)
                if hasattr(pred, 'next_state'):
                    predictions[name] = pred.next_state
                else:
                    predictions[name] = pred
            except Exception as e:
                _logger.warning("predict 执行失败: %s", e)
                predictions[name] = state_vector
        
        aligned_state = self._aligner.align(predictions)
        consistency = self._aligner.compute_consistency(predictions)
        
        # [P0-4 统一收口 2026-08-27] 可微主干为主导（与训练共享权重），
        # numpy 对齐器输出作辅助校正，使梯度回流直接改善推理输出。
        backbone_pred = _backbone_predict(self, state_vector)
        next_state = _fuse_backbone_aux(backbone_pred, aligned_state)
        
        return WorldModelPrediction(
            next_state=next_state,
            uncertainty=1.0 - consistency
        )
    
    def update(self, observation: WorldModelObservation) -> None:
        """更新所有子模型"""
        obs_np = observation.observation
        if obs_np.ndim == 3:
            obs_np = obs_np.flatten()
            if len(obs_np) > self._config.latent_dim:
                obs_np = obs_np[:self._config.latent_dim]
            elif len(obs_np) < self._config.latent_dim:
                obs_np = np.pad(obs_np, (0, self._config.latent_dim - len(obs_np)))
        
        for model in self._models.values():
            if hasattr(model, 'update'):
                model.update(observation)


class PhysicsPDEWorldModel(BaseWorldModel):
    """PDE世界模型 - 连续物理场模拟"""
    
    def __init__(self, config: Optional[WorldModelConfig] = None):
        super().__init__(config or WorldModelConfig(model_type="pde"))
        
        self._physics = None
        self._grid_size = int(np.sqrt(self._config.latent_dim))
        if self._grid_size * self._grid_size != self._config.latent_dim:
            self._grid_size = int(np.ceil(np.sqrt(self._config.latent_dim)))
        
        self._init_components()
    
    def _init_components(self):
        """初始化PDE物理引擎"""
        from ..component_set.physics.pde.physics import PDEPhysics
        
        self._physics = PDEPhysics(
            grid_size=self._grid_size,
            equations=["heat", "wave"]
        )
    
    def predict(
        self,
        state: Any,
        action: Optional[Any] = None,
        horizon: int = 1
    ) -> WorldModelPrediction:
        """基于PDE的预测"""
        if isinstance(state, WorldModelState):
            state_vector = state.latent
        else:
            state_vector = np.asarray(state)
        
        target_size = self._grid_size * self._grid_size
        if len(state_vector) != target_size:
            state_vector = np.resize(state_vector, target_size)
        
        # [P0-4 统一收口 2026-08-27] 可微主干逐级推进（与训练共享权重），
        # PDE 物理项仅作辅助校正，使梯度回流直接改善推理输出。
        backbone_states = []
        current = state_vector.copy()
        for _ in range(horizon):
            current = _backbone_predict(self, current)
            backbone_states.append(current)
        
        if horizon == 1:
            physics_pred = self._physics.step(state_vector, action)
            next_state = _fuse_backbone_aux(backbone_states[0], physics_pred)
            trajectory = None
        else:
            trajectory = []
            physics_state = state_vector.copy()
            for i in range(horizon):
                physics_state = self._physics.step(physics_state, action)
                fused = _fuse_backbone_aux(backbone_states[i], physics_state)
                trajectory.append(WorldModelState(
                    latent=fused[:self._config.latent_dim],
                    timestamp=float(i + 1),
                    confidence=0.9
                ))
            next_state = trajectory[-1].latent
        
        next_state = next_state[:self._config.latent_dim]
        
        return WorldModelPrediction(
            next_state=next_state,
            uncertainty=0.05,
            trajectory=trajectory
        )

    def update(self, observation: WorldModelObservation) -> None:
        """更新PDE状态"""
        obs_np = observation.observation
        
        if obs_np.ndim == 3:
            obs_np = obs_np.flatten()
        
        target_size = self._grid_size * self._grid_size
        if len(obs_np) != target_size:
            obs_np = np.resize(obs_np, target_size)
        
        self._physics.step(obs_np)


# [命名归一化 P0] PDEWorldModelSpecialized → PhysicsPDEWorldModel：
# 权威名为物理域风格（去掉"WorldModel"非预测语义），旧名保留为兼容别名。
PDEWorldModelSpecialized = PhysicsPDEWorldModel
PDEWorldModel = PhysicsPDEWorldModel