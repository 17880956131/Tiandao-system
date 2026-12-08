# -*- coding: utf-8 -*-
"""
好奇心引擎（权重化预测误差版） - 感知学习层组件

[B线查重 2026-11-09 正名]
  - 本类是**权重化实现**：self.predictor = nn.Sequential(...)，novelty = MSE(pred, next_state)，
    由可训练权重决定、随收敛自动衰减。这与 cognitive/curiosity/engine.py 的启发式
    （人工系数 EMA，无可训练参数）是两种不同语义。
  - **当前未接线（三层证据，2026-11-09 统筹复核）**：
    (1) unified_training.yaml 的 trainable_components 段（:1916 起）未列本 id → 不进统一训练图；
    (2) LearningTree 虽在 phases.perception 列出 curiosity_engine（unified_training.yaml:1753），
        并映射到 learning_tree_components.yaml:12（import_path=".curiosity_engine" 即本文件），
        但 LearningTree 类在全库无任何实例化点——unified_training.yaml:1913 自述
        "LearningTree 从未实例化 → 全库无实例化点"，src 全目录 grep 亦仅见类定义与
        learning_tree/__init__.py 的重导出。故本对象当前根本不会被构造；
    (3) 即便将来实例化，batch 缺 next_state 时 :102 loss 恒零（见下条）。
  - **forward() 是桩**：:76 恒返回 torch.tensor(0.0)，不可用于推理。
    真链路只有 train_step() / get_curiosity_reward()。
  - **接线前置条件未满足**：batch 里必须有真实 next_state（brain_state 的下一帧），
    否则 :102 novelty_loss = torch.tensor(0.0, requires_grad=True) 恒零、权重学不动。

核心功能：
  1. 衡量环境的新奇性（预测误差）
  2. 驱动智能体探索未知
  3. 调节学习强度（新奇性越高，学习越积极）

在学习树中的位置：
  第一层：感知学习 → 好奇心引擎

创建时间：2026-09-28
"""
from __future__ import annotations

import logging
from typing import Dict, Any, Optional
import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger(__name__)


class CuriosityEngine(BaseTrainableComponent):
    """好奇心引擎 - 衡量环境新奇性，驱动探索"""
    
    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 256,
        output_dim: int = 1,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.config = config or {}
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # 预测模型（预测下一状态，误差衡量新奇性）
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),  # 预测下一状态
        )
        
        # 好奇心强度调节
        self.curiosity_scale = self.config.get("curiosity_scale", 1.0)
        self.epsilon = self.config.get("epsilon", 0.1)  # 探索率
        
        logger.info("CuriosityEngine 初始化: input_dim=%d, hidden_dim=%d",
                    input_dim, hidden_dim)
    
    def get_component_name(self) -> str:
        return "curiosity_engine"
    
    def forward(self, current_state: torch.Tensor) -> torch.Tensor:
        """
        前向计算：
        1. 预测下一状态
        2. 计算预测误差（新奇性）
        3. 返回好奇心奖励
        """
        # 预测下一状态
        predicted_next = self.predictor(current_state)
        
        # 计算预测误差（这里用当前状态作为近似，实际应该用真实下一状态）
        # 实际使用时，应该在 train_step 里传入真实下一状态
        novelty = torch.tensor(0.0, device=current_state.device)
        
        return novelty
    
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """单步学习"""
        # 从 batch 中提取数据
        current_state = batch.get("brain_state", None)
        next_state = batch.get("next_state", None)
        
        if current_state is None:
            # 没有数据，返回空 loss
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"curiosity/available": 0},
                auxiliary_losses={},
            )
        
        # 预测下一状态
        predicted_next = self.predictor(current_state)
        
        # 计算预测误差（新奇性）
        if next_state is not None:
            novelty_loss = nn.functional.mse_loss(predicted_next, next_state)
        else:
            # 没有真实下一状态，用当前状态作为近似
            novelty_loss = torch.tensor(0.0, requires_grad=True)
        
        # 好奇心奖励（预测误差越大，好奇心越强）
        curiosity_reward = novelty_loss.detach() * self.curiosity_scale
        
        return TrainStepResult(
            loss=novelty_loss,
            metrics={
                "curiosity/novelty_loss": novelty_loss.item(),
                "curiosity/reward": curiosity_reward.item(),
                "curiosity/step": global_step,
            },
            auxiliary_losses={},
        )
    
    def get_curiosity_reward(self, current_state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        """获取好奇心奖励"""
        predicted_next = self.predictor(current_state)
        novelty = nn.functional.mse_loss(predicted_next, next_state)
        return novelty * self.curiosity_scale
    
    def should_explore(self, step: int) -> bool:
        """决定是否探索（epsilon-greedy）"""
        import random
        return random.random() < self.epsilon
