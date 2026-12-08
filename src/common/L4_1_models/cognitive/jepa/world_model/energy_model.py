# -*- coding: utf-8 -*-
"""
能量模型 - 用于预测不确定性和多模态输出
实现杨立昆提出的能量基模型，用于评估预测质量
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

class EnergyBasedModel(nn.Module):
    """能量基模型 - 评估状态和预测的合理性"""
    
    def __init__(self, state_dim=256, action_dim=64, 
                 hidden_dims=[512, 256, 128], temperature=0.1):
        """初始化能量基模型
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            hidden_dims: 隐藏层维度列表
            temperature: 温度参数
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.temperature = temperature
        
        # 构建能量网络
        layers = []
        prev_dim = state_dim * 2 + action_dim  # 当前状态 + 下一状态 + 动作
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim
        
        # 输出单个能量值
        layers.append(nn.Linear(prev_dim, 1))
        
        self.energy_net = nn.Sequential(*layers)
        
        # 多模态采样网络（用于生成多个可能的预测
        self.sampler = nn.Sequential(
            nn.Linear(state_dim + action_dim + 64, state_dim * 2),
            nn.GELU(),
            nn.Linear(state_dim * 2, state_dim),
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, state_t: torch.Tensor, action: torch.Tensor, 
                state_t1: torch.Tensor) -> torch.Tensor:
        """计算能量值
        
        Args:
            state_t: 当前状态
            action: 动作
            state_t1: 下一状态
        
        Returns:
            能量值 (越小表示越合理
        """
        # 拼接输入
        combined = torch.cat([state_t, action, state_t1], dim=-1)
        
        # 计算能量
        energy = self.energy_net(combined)
        
        # 温度缩放
        return energy / self.temperature
    
    def compute_prediction_energy(self, state_t: torch.Tensor, action: torch.Tensor, 
                                predictions: torch.Tensor) -> torch.Tensor:
        """计算多个预测的能量
        
        Args:
            state_t: 当前状态
            action: 动作
            predictions: 多个预测 [batch_size, num_samples, state_dim]
        
        Returns:
            每个预测的能量 [batch_size, num_samples]
        """
        batch_size, num_samples, _ = predictions.shape
        
        # 扩展state_t和action
        state_t_expanded = state_t.unsqueeze(1).repeat(1, num_samples, 1)
        action_expanded = action.unsqueeze(1).repeat(1, num_samples, 1)
        
        # 重塑并计算能量
        flat_states = state_t_expanded.reshape(batch_size * num_samples, -1)
        flat_actions = action_expanded.reshape(batch_size * num_samples, -1)
        flat_predictions = predictions.reshape(batch_size * num_samples, -1)
        
        energies = self.forward(flat_states, flat_actions, flat_predictions)
        return energies.reshape(batch_size, num_samples)
    
    def sample_multimodal(self, state_t: torch.Tensor, action: torch.Tensor, 
                       num_samples=10, return_energies=True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """采样多模态预测
        
        Args:
            state_t: 当前状态
            action: 动作
            num_samples: 采样数量
            return_energies: 是否返回能量值
        
        Returns:
            预测样本和可选的能量值
        """
        batch_size = state_t.shape[0]
        
        # 随机噪声
        noise = torch.randn(batch_size, num_samples, 64, device=state_t.device)
        
        # 扩展state和action
        state_expanded = state_t.unsqueeze(1).repeat(1, num_samples, 1)
        action_expanded = action.unsqueeze(1).repeat(1, num_samples, 1)
        
        # 拼接并采样
        sampler_input = torch.cat([state_expanded, action_expanded, noise], dim=-1)
        samples = self.sampler(sampler_input.reshape(batch_size * num_samples, -1))
        samples = samples.reshape(batch_size, num_samples, self.state_dim)
        
        if return_energies:
            energies = self.compute_prediction_energy(state_t, action, samples)
            return samples, energies
        
        return samples, None
    
    def get_lowest_energy_prediction(self, state_t: torch.Tensor, action: torch.Tensor, 
                                  candidates: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """选择能量最低的预测
        
        Args:
            state_t: 当前状态
            action: 动作
            candidates: 候选预测
        
        Returns:
            最佳预测和对应的索引
        """
        energies = self.compute_prediction_energy(state_t, action, candidates)
        
        # 选择能量最低的
        best_indices = torch.argmin(energies, dim=1)
        batch_size = candidates.shape[0]
        
        best_predictions = candidates[torch.arange(batch_size), best_indices]
        
        return best_predictions, best_indices


class PhysicsEnergyModel(nn.Module):
    """物理能量模型 - 结合物理引擎和能量模型"""
    
    def __init__(self, state_dim=256, physics_state_dim=128, action_dim=64):
        """初始化物理能量模型
        
        Args:
            state_dim: 状态维度
            physics_state_dim: 物理状态维度
            action_dim: 动作维度
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.physics_state_dim = physics_state_dim
        
        # 状态到物理状态的投影
        self.state_to_physics = nn.Linear(state_dim, physics_state_dim)
        
        # 物理到状态的投影
        self.physics_to_state = nn.Linear(physics_state_dim, state_dim)
        
        # 能量模型
        self.energy_model = EnergyBasedModel(
            state_dim=state_dim, action_dim=action_dim
        )
        
        # 物理一致性检查网络
        self.physics_checker = nn.Sequential(
            nn.Linear(physics_state_dim * 2, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
    
    def forward(self, state_t: torch.Tensor, action: torch.Tensor, 
                state_t1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算总能量（包含物理一致性能量
        
        Args:
            state_t: 当前状态
            action: 动作
            state_t1: 下一状态
        
        Returns:
            总能量和物理一致性能量
        """
        # 标准能量
        standard_energy = self.energy_model(state_t, action, state_t1)
        
        # 物理一致性检查
        physics_t = self.state_to_physics(state_t)
        physics_t1 = self.state_to_physics(state_t1)
        
        physics_energy = self.physics_checker(
            torch.cat([physics_t, physics_t1], dim=-1)
        )
        
        # 总能量
        total_energy = standard_energy + 0.5 * physics_energy
        
        return total_energy, physics_energy
    
    def get_physics_consistency_score(self, state: torch.Tensor) -> torch.Tensor:
        """获取物理一致性分数
        
        Args:
            state: 状态
        
        Returns:
            一致性分数 (越高越一致
        """
        physics_state = self.state_to_physics(state)
        reconstructed = self.physics_to_state(physics_state)
        
        # 重建误差作为一致性分数
        consistency = 1.0 - torch.norm(state - reconstructed, dim=-1, keepdim=True) / torch.norm(state, dim=-1, keepdim=True)
        
        return consistency


class SimplePhysicsEngine(nn.Module):
    """(P37 审计：项目共约100个Engine类。SimplePhysicsEngine是简单物理引擎，用于JEPA世界模型演示集成，物理更新网络。与PurePhysicsEngine/FreqPINNPhysicsEngine功能部分重叠。)
    简单物理引擎 - 用于演示集成"""
    
    def __init__(self, physics_state_dim=128):
        """初始化简单物理引擎"""
        super().__init__()
        self.physics_state_dim = physics_state_dim
        
        # 物理更新网络
        self.physics_update = nn.Sequential(
            nn.Linear(physics_state_dim + 64, physics_state_dim * 2),
            nn.GELU(),
            nn.Linear(physics_state_dim * 2, physics_state_dim),
        )
        
        # 速度和加速度跟踪
        self.velocity_projection = nn.Linear(physics_state_dim, physics_state_dim // 2)
        self.acceleration_projection = nn.Linear(physics_state_dim // 2, physics_state_dim // 4)
    
    def step(self, physics_state: torch.Tensor, action: torch.Tensor, 
             dt=0.01) -> torch.Tensor:
        """物理步进
        
        Args:
            physics_state: 物理状态
            action: 动作
            dt: 时间步长
        
        Returns:
            下一时刻物理状态
        """
        # 简单的物理更新
        velocity = self.velocity_projection(physics_state)
        
        # 动作影响速度
        updated_velocity = velocity + action[:, :self.physics_state_dim // 2] * dt
        
        # 位置更新
        physics_input = torch.cat([physics_state, updated_velocity], dim=-1)
        next_physics_state = self.physics_update(physics_input)
        
        return next_physics_state
