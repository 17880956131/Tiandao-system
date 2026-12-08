# -*- coding: utf-8 -*-
"""
JEPA动力学预测器 - 在抽象表示空间中预测未来
实现杨立昆提出的预测架构，在嵌入空间进行预测

职责：
  在抽象表示空间做"下一状态"预测，是真正的动力学预测核心。
  JEPAPredictor 为兼容别名（等价于 JEPADynamicsPredictor），保留以维持既有导入路径。
"""

import torch
import torch.nn as nn
from typing import List, Tuple

class JEPADynamicsPredictor(nn.Module):
    """JEPA动力学预测器 - 在表示空间中预测未来状态"""
    
    def __init__(self, embedding_dim=256, action_dim=64, 
                 hidden_dims=[512, 512, 256], dropout=0.15):
        """初始化JEPA预测器
        
        Args:
            embedding_dim: 嵌入维度
            action_dim: 动作维度
            hidden_dims: 隐藏层维度列表
            dropout: dropout概率
        """
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.action_dim = action_dim
        
        # 构建预测网络
        layers = []
        prev_dim = embedding_dim + action_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, embedding_dim))
        
        self.predictor = nn.Sequential(*layers)
        
        # 不确定性头
        self.uncertainty_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, 1)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, z_t: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """预测下一时刻的嵌入表示
        
        Args:
            z_t: 当前时刻嵌入 [batch_size, embedding_dim]
            action: 动作 [batch_size, action_dim]
        
        Returns:
            z_t1_pred: 预测的下一时刻嵌入
            uncertainty: 预测不确定性
        """
        # 拼接嵌入和动作
        combined = torch.cat([z_t, action], dim=-1)
        
        # 预测
        z_t1_pred = self.predictor(combined)
        
        # 计算不确定性
        uncertainty = torch.sigmoid(self.uncertainty_head(z_t1_pred))
        
        return z_t1_pred, uncertainty
    
    def predict_sequence(self, z_initial: torch.Tensor, 
                         actions: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """预测多步序列
        
        Args:
            z_initial: 初始嵌入
            actions: 动作序列
        
        Returns:
            预测的嵌入序列和不确定性序列
        """
        predictions = []
        uncertainties = []
        
        current_z = z_initial
        
        for action in actions:
            z_pred, uncertainty = self.forward(current_z, action)
            predictions.append(z_pred)
            uncertainties.append(uncertainty)
            current_z = z_pred
        
        return torch.stack(predictions, dim=1), torch.stack(uncertainties, dim=1)


class HierarchicalJEPAPredictor(nn.Module):
    """分层JEPA预测器 - 支持多时间尺度预测
    
    包含高层和低层预测器
    - 高层：长期概念预测
    - 低层：短期物理预测
    """
    
    def __init__(self, 
                 embedding_dim=256, action_dim=64, 
                 high_level_dim=512,
                 num_high_level_steps=5, num_low_level_steps=10):
        """初始化分层JEPA预测器
        
        Args:
            embedding_dim: 嵌入维度
            action_dim: 动作维度
            high_level_dim: 高层表示维度
            num_high_level_steps: 高层预测步数
            num_low_level_steps: 低层预测步数
        """
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.high_level_dim = high_level_dim
        self.action_dim = action_dim
        self.num_high_level_steps = num_high_level_steps
        self.num_low_level_steps = num_low_level_steps
        
        # 高层预测器
        self.high_level = nn.Sequential(
            nn.Linear(high_level_dim + action_dim, high_level_dim),
            nn.LayerNorm(high_level_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(high_level_dim, high_level_dim),
            nn.LayerNorm(high_level_dim),
            nn.GELU(),
            nn.Linear(high_level_dim, high_level_dim),
        )
        
        # 低层预测器（受高层指导）
        self.low_level = nn.Sequential(
            nn.Linear(embedding_dim + high_level_dim + action_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, embedding_dim),
        )
        
        # 高低层转换层
        self.high_to_low = nn.Linear(high_level_dim, embedding_dim)
        self.low_to_high = nn.Linear(embedding_dim, high_level_dim)
    
    def forward(self, z_t: torch.Tensor, action: torch.Tensor,
               high_level_condition=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """分层预测
        
        Args:
            z_t: 当前嵌入
            action: 动作
            high_level_condition: 可选的高层条件
        
        Returns:
            低层预测、高层预测、不确定性
        """
        # 如果没有提供高层条件，自己预测
        if high_level_condition is None:
            # 从当前嵌入转换到高层
            high_initial = self.low_to_high(z_t)
            high_input = torch.cat([high_initial, action], dim=-1)
            high_pred = self.high_level(high_input)
        else:
            high_pred = high_level_condition
        
        # 低层预测，受高层指导
        low_input = torch.cat([z_t, high_pred, action], dim=-1)
        low_pred = self.low_level(low_input)
        
        # 计算不确定性
        uncertainty = torch.sigmoid(torch.mean(torch.abs(low_pred - z_t), dim=-1, keepdim=True))
        
        return low_pred, high_pred, uncertainty
    
    def predict_hierarchical_sequence(self, z_initial: torch.Tensor,
                                   actions: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """分层序列预测
        
        Args:
            z_initial: 初始嵌入
            actions: 动作序列
        
        Returns:
            低层预测序列、高层预测序列
        """
        low_predictions = []
        high_predictions = []
        
        current_z = z_initial
        current_high = self.low_to_high(z_initial)
        
        # 首先进行高层预测（大步数
        for high_step in range(self.num_high_level_steps):
            if high_step < len(actions):
                action = actions[high_step]
            else:
                action = torch.zeros_like(actions[0])
            
            high_input = torch.cat([current_high, action], dim=-1)
            current_high = self.high_level(high_input)
            high_predictions.append(current_high)
            
            # 在每个高层步中进行多个低层预测
            for low_step in range(self.num_low_level_steps):
                action_idx = high_step * self.num_low_level_steps + low_step
                action_idx = min(action_idx, len(actions) - 1)
                
                low_input = torch.cat([
                    current_z, current_high, actions[action_idx]], dim=-1)
                current_z = self.low_level(low_input)
                low_predictions.append(current_z)
        
        return (torch.stack(low_predictions, dim=1), 
                torch.stack(high_predictions, dim=1))


# === 兼容别名：JEPAPredictor ≡ JEPADynamicsPredictor ===
# 保留旧名以维持既有导入路径（见 docs/design/世界模型本质化命名清单.md 3.2）
JEPAPredictor = JEPADynamicsPredictor

__all__ = [
    "JEPADynamicsPredictor",
    "JEPAPredictor",
    "HierarchicalJEPAPredictor",
]
