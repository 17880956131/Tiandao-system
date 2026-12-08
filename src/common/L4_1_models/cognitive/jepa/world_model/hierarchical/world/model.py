# -*- coding: utf-8 -*-
"""
分层JEPA世界模型 - 整合所有组件
集成了编码器、预测器、能量模型、认知矩阵和物理引擎
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List

from common.L4_1_models.cognitive.jepa.world_model.jepa_encoder import JEPAEncoder
from common.L4_1_models.cognitive.jepa.world_model.jepa_predictor import (
    JEPADynamicsPredictor,
    HierarchicalJEPAPredictor
)
from common.L4_1_models.cognitive.jepa.world_model.energy_model import (
    EnergyBasedModel,
    PhysicsEnergyModel,
    SimplePhysicsEngine
)
from common.L4_1_models.cognitive.jepa.world_model.jepa_config import JEPAConfig


from common.L4_1_models.cognitive.jepa.world_model.hierarchical.world.jepa_world_model_trainable_mixin import (
    HierarchicalJEPAWorldModelTrainableMixin,
)


class HierarchicalJEPAWorldModel(nn.Module, HierarchicalJEPAWorldModelTrainableMixin):
    """
    分层JEPA世界模型 - 整合杨立昆架构与现有组件
    
    组件:
    - JEPA编码器: 将观测映射到抽象表示
    - 分层预测器: 高层(认知) + 低层(物理)预测
    - 能量模型: 评估预测合理性
    - 认知矩阵集成: 高层指导
    - 物理引擎: 物理规律约束
    """
    
    def __init__(self, config: Optional[JEPAConfig] = None,
                 visual_dim: Optional[int] = None,
                 embedding_dim: Optional[int] = None,
                 action_dim: Optional[int] = None):
        """初始化分层JEPA世界模型
        
        Args:
            config: JEPA配置对象
            visual_dim: 视觉输入维度（覆盖config）
            embedding_dim: 嵌入维度（覆盖config）
            action_dim: 动作维度（覆盖config）
        """
        super().__init__()
        self._component_name = "jepa_hierarchical_world_model"  # [P246] 注册名
        
        self.config = config or JEPAConfig()
        
        # [P376] 允许从单个参数覆盖配置
        if visual_dim is not None:
            self.config.visual_dim = visual_dim
        if embedding_dim is not None:
            self.config.embedding_dim = embedding_dim
        if action_dim is not None:
            self.config.action_dim = action_dim
        
        # 组件初始化
        self.encoder = JEPAEncoder(
            visual_dim=self.config.visual_dim,
            embedding_dim=self.config.embedding_dim,
            hidden_dims=self.config.encoder_hidden_dims,
            dropout=self.config.encoder_dropout,
            use_layer_norm=self.config.use_layer_norm
        )
        
        if self.config.hierarchical:
            self.predictor = HierarchicalJEPAPredictor(
                embedding_dim=self.config.embedding_dim,
                action_dim=self.config.action_dim,
                high_level_dim=self.config.high_level_dim,
                num_high_level_steps=self.config.high_level_steps,
                num_low_level_steps=self.config.low_level_steps
            )
        else:
            self.predictor = JEPADynamicsPredictor(
                embedding_dim=self.config.embedding_dim,
                action_dim=self.config.action_dim,
                hidden_dims=self.config.predictor_hidden_dims,
                dropout=self.config.predictor_dropout
            )
        
        # 能量模型
        if self.config.integrate_physics:
            self.energy_model = PhysicsEnergyModel(
                state_dim=self.config.embedding_dim,
                physics_state_dim=self.config.physics_state_dim,
                action_dim=self.config.action_dim
            )
            self.physics_engine = SimplePhysicsEngine(
                physics_state_dim=self.config.physics_state_dim
            )
        else:
            self.energy_model = EnergyBasedModel(
                state_dim=self.config.embedding_dim,
                action_dim=self.config.action_dim,
                hidden_dims=self.config.energy_hidden_dims,
                temperature=self.config.energy_temperature
            )
        
        # 认知矩阵集成（高层表示）
        if self.config.integrate_cognitive_matrix:
            # 投影层，确保认知状态与高层维度兼容
            self.cognitive_projection = nn.Sequential(
                nn.Linear(self.config.cognitive_attention_dim, self.config.high_level_dim),
                nn.GELU(),
                nn.Linear(self.config.high_level_dim, self.config.high_level_dim),
            )
            
            self.cognitive_integration = nn.Sequential(
                nn.Linear(self.config.embedding_dim + self.config.high_level_dim, 
                          self.config.high_level_dim),
                nn.GELU(),
                nn.Linear(self.config.high_level_dim, self.config.high_level_dim),
            )
        
        # 解码器（将嵌入空间转换回物理引擎可用的格式）
        self.decoder = nn.Sequential(
            nn.Linear(self.config.embedding_dim, self.config.embedding_dim * 2),
            nn.GELU(),
            nn.Linear(self.config.embedding_dim * 2, 
                      self.config.physics_state_dim if self.config.integrate_physics else self.config.embedding_dim),
        )
        
        # 物理状态编码器（将物理状态编码回嵌入空间）
        if self.config.integrate_physics:
            self.physics_encoder = nn.Sequential(
                nn.Linear(self.config.physics_state_dim, self.config.embedding_dim),
                nn.GELU(),
                nn.Linear(self.config.embedding_dim, self.config.embedding_dim),
            )
        
        self.visual_dim = self.config.visual_dim
        self.embedding_dim = self.config.embedding_dim
        self.action_dim = self.config.action_dim
    
    def forward(self, visual_obs: torch.Tensor, action: Optional[torch.Tensor] = None,
               cognitive_state: Optional[torch.Tensor] = None,
               return_energy: bool = False,
               return_cognitive: bool = False) -> Dict[str, Any]:
        """
        分层JEPA世界模型的前向传播

        Args:
            visual_obs: 视觉观测 [batch_size, visual_dim]
            action: 动作 [batch_size, action_dim]（可选；缺省补零动作）
            cognitive_state: 可选的认知矩阵状态
            return_energy: 是否返回能量值
            return_cognitive: 是否返回认知更新

        Returns:
            包含预测状态、能量等信息的字典
        """
        # [P608] 引擎单输入路由（io_input_mixin:371）只喂 visual_obs，action 无来源。
        # 补零动作张量 → 零动作下的动力学预测，输出语义不变（仅入口容错，不改模型结构/训练）。
        if action is None:
            action = torch.zeros(
                visual_obs.shape[0], self.config.action_dim,
                device=visual_obs.device, dtype=visual_obs.dtype)

        results = {}

        # 1. 编码：观测 -> 抽象表示
        z_t = self.encoder(visual_obs)
        results['z_t'] = z_t
        
        # 2. 集成认知矩阵状态（如果可用）
        cognitive_cond = None
        if cognitive_state is not None and self.config.integrate_cognitive_matrix:
            cognitive_cond = self._integrate_cognitive(z_t, cognitive_state)
            results['cognitive_conditioning'] = cognitive_cond
        
        # 3. 预测
        if self.config.hierarchical:
            z_t1, high_pred, uncertainty = self.predictor(z_t, action, cognitive_cond)
            results['z_t1_pred'] = z_t1
            results['high_level_prediction'] = high_pred
            results['uncertainty'] = uncertainty
        else:
            z_t1, uncertainty = self.predictor(z_t, action)
            results['z_t1_pred'] = z_t1
            results['uncertainty'] = uncertainty
        
        # 4. 物理引擎集成（如果启用）
        if self.config.integrate_physics:
            physics_state = self.decoder(z_t1)
            next_physics = self.physics_engine.step(physics_state, action)
            
            # 物理约束的预测（使用物理编码器）
            physics_constrained = self.physics_encoder(next_physics)
            results['physics_state'] = next_physics
            results['physics_constrained_prediction'] = physics_constrained
            
            # 结合JEPA预测和物理预测
            alpha = 0.7  # 可以通过学习获得
            final_pred = alpha * z_t1 + (1 - alpha) * physics_constrained
            results['final_prediction'] = final_pred
        else:
            results['final_prediction'] = z_t1
        
        # 5. 能量模型评估
        if return_energy:
            if self.config.integrate_physics:
                total_energy, physics_energy = self.energy_model(
                    z_t, action, results['final_prediction']
                )
                results['total_energy'] = total_energy
                results['physics_energy'] = physics_energy
            else:
                energy = self.energy_model(z_t, action, results['final_prediction'])
                results['energy'] = energy
        
        return results
    
    def _integrate_cognitive(self, z: torch.Tensor, 
                          cognitive_state: torch.Tensor) -> torch.Tensor:
        """
        集成认知矩阵状态
        
        Args:
            z: 当前嵌入
            cognitive_state: 认知矩阵状态
        
        Returns:
            集成后的高层表示
        """
        # 投影认知状态到高层空间
        if cognitive_state.shape[-1] != self.config.high_level_dim:
            cognitive_proj = self.cognitive_projection(cognitive_state)
        else:
            cognitive_proj = cognitive_state
        
        # 简单融合（嵌入 + 认知状态）
        combined = torch.cat([z, cognitive_proj], dim=-1)
        integrated = self.cognitive_integration(combined)
        
        return integrated
    
    def predict_sequence(self, initial_obs: torch.Tensor, 
                       actions: List[torch.Tensor],
                       cognitive_trajectory: Optional[List[torch.Tensor]] = None,
                       use_multimodal_sampling: bool = False,
                       num_samples: int = 5) -> Dict[str, Any]:
        """
        预测序列轨迹
        
        Args:
            initial_obs: 初始观测
            actions: 动作序列
            cognitive_trajectory: 可选的认知状态序列
            use_multimodal_sampling: 是否使用多模态采样
            num_samples: 采样数量
        
        Returns:
            预测轨迹和其他信息
        """
        predictions = []
        energy_trajectory = []
        uncertainties = []
        
        current_obs = initial_obs
        
        for i, action in enumerate(actions):
            cognitive_state = cognitive_trajectory[i] if cognitive_trajectory is not None else None
            
            # 多模态采样（如果启用）
            if use_multimodal_sampling and num_samples > 1:
                z_t = self.encoder(current_obs)
                candidates, energies = self.energy_model.sample_multimodal(z_t, action, num_samples=num_samples)
                
                # 选择能量最低的
                best_idx = torch.argmin(energies, dim=1)
                z_t1 = candidates[torch.arange(candidates.shape[0]), best_idx]
                energy_trajectory.append(energies)
            else:
                result = self.forward(current_obs, action, cognitive_state, return_energy=True)
                z_t1 = result['final_prediction']
                energy_trajectory.append(result.get('energy', result.get('total_energy')))
            
            uncertainties.append(result.get('uncertainty', torch.zeros_like(z_t1[:, :1])))
            predictions.append(z_t1)
            
            # 下一步观测（简化假设：预测的嵌入可直接用于下一步）
            # 在实际应用中，需要有一个解码器将嵌入转回像素空间
            current_obs = current_obs  # 实际应该是解码后的
        
        return {
            'predictions': torch.stack(predictions, dim=1),
            'energies': energy_trajectory,
            'uncertainties': torch.stack(uncertainties, dim=1),
        }
    
    def compute_jepa_loss(self, z_t: torch.Tensor, z_t1_pred: torch.Tensor, 
                      z_t1_target: torch.Tensor,
                      energy: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算JEPA损失函数（自监督）
        
        Args:
            z_t: 当前时刻嵌入
            z_t1_pred: 预测的下一时刻嵌入
            z_t1_target: 真实的下一时刻嵌入（来自真实观测的编码）
            energy: 可选的能量值
        
        Returns:
            总损失
        """
        # 预测损失
        pred_loss = F.mse_loss(z_t1_pred, z_t1_target.detach())
        
        # 能量损失（如果可用）
        if energy is not None:
            energy_loss = torch.mean(energy)
        else:
            energy_loss = torch.tensor(0.0, device=pred_loss.device)
        
        # 对比损失（保持表示空间的一致性）
        batch_size = z_t.shape[0]
        if batch_size > 1:
            similarity = F.cosine_similarity(z_t.unsqueeze(1), z_t.unsqueeze(0), dim=-1)
            contrastive_loss = F.mse_loss(similarity, torch.eye(batch_size, device=z_t.device))
        else:
            contrastive_loss = torch.tensor(0.0, device=pred_loss.device)
        
        # 总损失
        total_loss = (
            self.config.jepa_loss_weight * pred_loss +
            self.config.energy_loss_weight * energy_loss +
            self.config.contrastive_loss_weight * contrastive_loss
        )
        
        return total_loss
    
    def get_embedding_dim(self) -> int:
        """获取嵌入维度"""
        return self.config.embedding_dim
    
    def get_action_dim(self) -> int:
        """获取动作维度"""
        return self.config.action_dim
    
    def get_visual_dim(self) -> int:
        """获取视觉维度"""
        return self.config.visual_dim
    
    def sample(self, visual_obs: torch.Tensor, action: torch.Tensor, 
              num_samples: int = 5,
              cognitive_state: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """
        多模态采样：生成多个可能的未来预测
        
        Args:
            visual_obs: 视觉观测
            action: 动作
            num_samples: 采样数量
            cognitive_state: 可选的认知状态
        
        Returns:
            包含多个预测的字典
        """
        results = {}
        visual_obs.shape[0]
        
        # 编码当前观测
        z_t = self.encoder(visual_obs)
        results['z_t'] = z_t
        
        # 集成认知矩阵（如果可用）
        cognitive_cond = None
        if cognitive_state is not None and self.config.integrate_cognitive_matrix:
            cognitive_cond = self._integrate_cognitive(z_t, cognitive_state)
        
        # 多次采样（添加小扰动）
        z_pred_samples = []
        energy_samples = []
        
        for i in range(num_samples):
            # 对当前嵌入添加小扰动
            z_t_noisy = z_t + torch.randn_like(z_t) * 0.1
            
            # 预测
            if self.config.hierarchical:
                z_t1, _, _ = self.predictor(z_t_noisy, action, cognitive_cond)
            else:
                z_t1, _ = self.predictor(z_t_noisy, action)
            
            # 物理约束（如果启用）
            if self.config.integrate_physics:
                physics_state = self.decoder(z_t1)
                next_physics = self.physics_engine.step(physics_state, action)
                physics_constrained = self.physics_encoder(next_physics)
                alpha = 0.7
                final_pred = alpha * z_t1 + (1 - alpha) * physics_constrained
            else:
                final_pred = z_t1
            
            # 计算能量
            energy = self.energy_model(z_t, action, final_pred)
            if isinstance(energy, tuple):
                energy = energy[0]
            
            z_pred_samples.append(final_pred)
            energy_samples.append(energy)
        
        # 堆叠结果
        results['z_pred_samples'] = torch.stack(z_pred_samples, dim=1)
        results['energy_samples'] = torch.stack(energy_samples, dim=1)
        
        return results


def create_world_model(task_type: str = 'general') -> HierarchicalJEPAWorldModel:
    """
    工厂函数：创建针对特定任务优化的世界模型
    
    Args:
        task_type: 任务类型 ('robotics', 'visual', 'physics', 'general')
    
    Returns:
        配置好的世界模型
    """
    # [P46-R5] 修复：原从 .jepa_config 导入不存在的 JepaTaskType 枚举导致
    # ImportError（create_world_model 一调用即崩）。get_jepa_config_by_task
    # 实际接受字符串任务名（当前返回默认配置），直接传字符串即可。
    from common.L4_1_models.cognitive.jepa.world_model.jepa_config import (
        get_jepa_config_by_task,
    )

    config = get_jepa_config_by_task(task_type)

    return HierarchicalJEPAWorldModel(config)


if __name__ == '__main__':
    # 简单测试
    print("Testing HierarchicalJEPAWorldModel...")
    
    model = create_world_model('general')
    
    # 创建测试数据
    batch_size = 2
    visual_obs = torch.randn(batch_size, model.get_visual_dim())
    action = torch.randn(batch_size, model.get_action_dim())
    cognitive_state = torch.randn(batch_size, 256)  # 256而不是128
    
    # 前向测试
    results = model(visual_obs, action, cognitive_state, return_energy=True, return_cognitive=True)
    
    print(f"Input visual obs shape: {visual_obs.shape}")
    print(f"Output embedding shape: {results['z_t'].shape}")
    print(f"Prediction shape: {results['final_prediction'].shape}")
    print(f"Uncertainty shape: {results['uncertainty'].shape}")
    
    if 'total_energy' in results:
        print(f"Energy computed: {results['total_energy'].shape}")
    
    print("Test passed!")
