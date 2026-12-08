# -*- coding: utf-8 -*-
"""
决策学习引擎 - 决策学习层核心组件（P414 升级）

核心功能：
  1. 学习最优策略（从状态到动作的映射）
  2. 价值函数估计（状态好坏的评估）
  3. 策略优化（根据反馈调整策略）
  4. [P414] 非自回归打分决策（参考 Laya 算法原理）

算法原理（参考 Laya）：
  - 不用自回归生成文本，直接给选项打分
  - 支持多种决策类型：choice（选择）/ score（打分）/ noul（布尔判断）
  - 问题类型嵌入：知道是在做什么类型的决策
  - 快速推理：一次前向完成所有决策

在学习树中的位置：
  第三层：决策学习 → 决策引擎

创建时间：2026-09-28
"""
from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger(__name__)


class DecisionEngine(BaseTrainableComponent):
    """决策学习引擎 - 学习最优策略（P414 升级：融入 Laya 非自回归打分算法）"""
    
    def __init__(
        self,
        state_dim: int = 128,
        action_dim: int = 6,
        hidden_dim: int = 256,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.config = config or {}
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # [P414] 问题类型嵌入（参考 Laya 的 Type Embedding）
        # 支持三种决策类型：choice（选择）、score（打分）、noul（布尔判断）
        self.num_decision_types = 3
        self.decision_type_embedding = nn.Embedding(self.num_decision_types, hidden_dim)
        
        # [P414] 选项编码器（参考 Laya 的 Scorer）
        # 把选项编码成向量，和状态拼接后打分
        self.option_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # [P414] 状态投影（state_dim → hidden_dim，用于非自回归打分）
        self.state_proj = nn.Linear(state_dim, hidden_dim)

        # [P414] 专用打分头（参考 Laya Scorer：LayerNorm+Linear+GELU+Linear→1）
        self.scorer = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        
        # 策略网络（Actor）- 输出动作概率
        self.actor = nn.Sequential(
            nn.Linear(state_dim + hidden_dim, hidden_dim),  # 状态 + 问题类型嵌入
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        
        # 价值网络（Critic）- 输出状态价值
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        
        logger.info("DecisionEngine 初始化 (P414 升级): state_dim=%d, action_dim=%d, hidden_dim=%d",
                    state_dim, action_dim, hidden_dim)

    def _zero_loss(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """构造一个有 grad_fn 的零损失（P0-2 合规）。

        用于无训练信号分支：禁止 torch.tensor(0.0, requires_grad=True)
        （叶子节点无 grad_fn，统一引擎 backward 会报警）。
        做法：用一个 require_grad 的标量参数乘 0，保证挂在计算图上。
        """
        # 取第一个可训练参数的 0 倍，自动对齐 device/dtype
        for p in self.parameters():
            if p.requires_grad:
                return p.sum() * 0.0
        return torch.zeros(1, device=device, requires_grad=True).sum()

    def get_component_name(self) -> str:
        return "decision_engine"

    @torch.no_grad()
    def compute_confidence(self, action_probs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """[P414] 计算决策自信度 4 维特征（后置信号，参考 Laya act_head）。

        这是**后置**门控：决策已经做完了，用这些特征判断"这次决策有多自信"，
        决定是否需要触发深度思考。不要把它当前置输入。

        Args:
            action_probs: (B, action_dim) softmax 后的概率分布
        Returns:
            dict:
              - top1_prob: (B,) 最高概率
              - margin: (B,) top1 - top2 的差距
              - entropy: (B,) 分布熵（越低越自信）
              - num_options: 标量 action_dim
        """
        sorted_probs, _ = action_probs.sort(dim=-1, descending=True)
        top1 = sorted_probs[:, 0]
        top2 = sorted_probs[:, 1] if sorted_probs.size(-1) > 1 else torch.zeros_like(top1)
        margin = top1 - top2
        # 熵：-sum(p * log p)，加 eps 防 log(0)
        entropy = -(action_probs * (action_probs + 1e-8).log()).sum(dim=-1)
        return {
            "top1_prob": top1,
            "margin": margin,
            "entropy": entropy,
            "num_options": float(action_probs.size(-1)),
        }

    @torch.no_grad()
    def should_think(self, confidence: Dict[str, torch.Tensor],
                     top1_threshold: float = 0.8,
                     margin_threshold: float = 0.3,
                     entropy_threshold: float = 0.5) -> torch.Tensor:
        """[P414] 后置深度思考门控。

        规则（全部满足才算高自信，直接用结果；否则触发深度思考）：
          - top1_prob > top1_threshold
          - margin > margin_threshold
          - entropy < entropy_threshold

        Args:
            confidence: compute_confidence() 返回的 dict
            top1_threshold/margin_threshold/entropy_threshold: 阈值
        Returns:
            (B,) bool Tensor: True=需要深度思考, False=直接用结果
        """
        high_conf = (
            (confidence["top1_prob"] > top1_threshold)
            & (confidence["margin"] > margin_threshold)
            & (confidence["entropy"] < entropy_threshold)
        )
        return ~high_conf  # 取反：不高自信 → 需要 think
    
    def forward(self, state: torch.Tensor, decision_type: int = 0):
        """前向计算：返回动作分布和状态价值
        
        Args:
            state: 状态向量 (B, state_dim)
            decision_type: 决策类型（0=choice, 1=score, 2=noul）
        """
        # [P414] 拼接问题类型嵌入
        type_emb = self.decision_type_embedding(
            torch.tensor([decision_type] * state.size(0), device=state.device)
        )
        state_with_type = torch.cat([state, type_emb], dim=-1)
        
        # 前向：Actor + Critic
        logits = self.actor(state_with_type)
        action_probs = F.softmax(logits, dim=-1)
        state_value = self.critic(state)
        
        return action_probs, state_value
    
    def score_options(self, state: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
        """[P414] 非自回归打分决策（参考 Laya 的 Scorer）
        
        不用生成文本，直接给每个选项打分！
        
        Args:
            state: 状态向量 (B, state_dim)
            options: 选项向量 (B, num_options, state_dim)
        
        Returns:
            每个选项的分数 (B, num_options)
        """
        # 编码选项
        option_emb = self.option_encoder(options)  # (B, num_options, hidden_dim)

        # 把状态投影到 hidden_dim，再广播到每个选项
        state_h = self.state_proj(state)  # (B, hidden_dim)
        state_expanded = state_h.unsqueeze(1).expand_as(option_emb)  # (B, num_options, hidden_dim)

        # 拼接状态和选项，用专用 scorer 打分
        combined = torch.cat([state_expanded, option_emb], dim=-1)  # (B, num_options, hidden_dim*2)
        scores = self.scorer(combined).squeeze(-1)  # (B, num_options)

        return scores
    
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """单步学习"""
        # 从 batch 中提取数据
        state = batch.get("brain_state", None)
        action = batch.get("action", None)
        reward = batch.get("reward", None)
        next_state = batch.get("next_state", None)
        done = batch.get("done", None)
        
        if state is None:
            return TrainStepResult(
                loss=self._zero_loss(),
                metrics={"decision/available": 0},
                auxiliary_losses={},
            )
        
        # 前向计算
        action_probs, state_value = self.forward(state)
        
        # 计算损失（P0-2：零损失必须挂在计算图上，禁止 torch.tensor(0.0, requires_grad=True)）
        zero_loss = self._zero_loss(device=state.device)
        policy_loss = zero_loss
        value_loss = zero_loss
        
        if reward is not None and next_state is not None:
            # 计算 TD 目标
            next_value = self.critic(next_state)  # (B, 1)
            # [P414 修复] 对齐形状：reward/done 通常是 (B,)，必须 reshape 成 (B,1)
            # 否则 (B,) + (B,1) 会广播成 (B,B)，导致 mse_loss 形状 warning 和 advantage 计算错误
            reward_r = reward.view_as(next_value) if reward.dim() == 1 else reward
            if done is not None:
                not_done = 1.0 - (done.view_as(next_value) if done.dim() == 1 else done)
            else:
                not_done = 0.0
            td_target = reward_r + 0.99 * next_value * not_done  # (B, 1)
            
            # 价值损失
            value_loss = F.mse_loss(state_value, td_target.detach())
            
            # 策略损失（简化版）
            advantage = (td_target - state_value).detach()  # (B, 1)
            if action is not None:
                log_prob = torch.log(action_probs.gather(1, action.unsqueeze(-1)).squeeze(-1) + 1e-8)  # (B,)
                policy_loss = -(log_prob * advantage.squeeze(-1)).mean()
        
        total_loss = policy_loss + value_loss
        
        return TrainStepResult(
            loss=total_loss,
            metrics={
                "decision/policy_loss": policy_loss.item() if isinstance(policy_loss, torch.Tensor) else policy_loss,
                "decision/value_loss": value_loss.item() if isinstance(value_loss, torch.Tensor) else value_loss,
                "decision/step": global_step,
            },
            auxiliary_losses={},
        )
