# -*- coding: utf-8 -*-
"""
多模态反馈学习系统 — P168 代码长度治理提取

从 multimodal.py 提取：FeedbackLearningSystem
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("MultimodalMatrix")


class FeedbackLearningSystem(nn.Module, BaseModule):
    """循环反馈学习系统 - 整合STDP学习和强化学习

    [P444] W_ca 学习不经 autograd（numpy STDP，no_grad 同步入 torch 头），未接入 unified_training
    [P444-torch化 2026-10-01] W_ca 已注册 nn.Parameter（可被统一优化器收集）；STDP 更新仍非梯度；未接入 unified_training
    """
    
    def __init__(self, cognitive_dim: int, action_dim: int = 5, lr: float = 0.001,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        self.cognitive_dim = cognitive_dim
        self.action_dim = action_dim
        self.lr = lr
        
        # 配置驱动的可学习层构建
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={
                'cognitive_dim': cognitive_dim,
                'action_dim': action_dim,
                'hidden_dim': cognitive_dim
            }
        )
        
        # W_ca 已注册为 nn.Parameter（[P444-torch化]），可被统一优化器收集；STDP 仍为非梯度更新
        self.W_ca = nn.Parameter(torch.randn(action_dim, cognitive_dim) * 0.01)
        
        self.pre_trace = np.zeros(cognitive_dim, dtype=np.float32)
        self.post_trace = np.zeros(action_dim, dtype=np.float32)
        
        self.tau_pre = 20.0
        self.tau_post = 20.0
        self.A_plus = 0.1
        self.A_minus = 0.12
        
        self.replay_buffer = deque(maxlen=10000)
        self.prediction_error = 0.0
        self.total_reward = 0.0
        self.episode_count = 0
    
    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — 策略网络和价值网络"""
        return [
            {
                'name': 'policy_head',
                'type': 'Linear',
                'args': {
                    'in_features': '${cognitive_dim}',
                    'out_features': '${action_dim}'
                }
            },
            {
                'name': 'value_head',
                'type': 'Linear',
                'args': {
                    'in_features': '${cognitive_dim}',
                    'out_features': 1
                }
            }
        ]
    
    def forward(self, x):
        """PyTorch 前向传播: 输出策略 logits 和价值估计"""
        policy = self.policy_head(x)
        value = self.value_head(x)
        return policy, value

    def _sync_policy_from_ca(self):
        """收口（inference-not-backprop）：将 STDP 学习到的 numpy W_ca 同步进 torch policy_head。

        policy_head.weight.shape == (action_dim, cognitive_dim) == W_ca.shape，
        因此把 W_ca 写入 policy_head 权重（bias 置零）后，被消费的 forward() 即反映 STDP 训练收益，
        不再停留在"torch 头从未训练"的割裂状态。
        """
        if not hasattr(self, "policy_head") or not hasattr(self, "W_ca"):
            return
        with torch.no_grad():
            self.policy_head.weight.copy_(self.W_ca.detach())
            if self.policy_head.bias is not None:
                self.policy_head.bias.zero_()

    def forward_np(self, cognitive_state: np.ndarray) -> np.ndarray:
        """NumPy 前向传播（兼容旧接口）: 认知状态 -> 动作分数

        收口（inference-not-backprop）：backbone 走可微 torch policy_head（已被 STDP 同步），
        aux 是 numpy W_ca；二者同为 (action_dim,) 动作分数，按 weight_backbone 加权融合。
        使 STDP 训练收益经由 policy_head 回流到该 numpy 推理接口。
        """
        cs = np.asarray(cognitive_state, dtype=np.float32)
        x_t = torch.from_numpy(cs).float()
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)
        with torch.no_grad():
            backbone = self.policy_head(x_t).squeeze(0).cpu().numpy()
        backbone = np.asarray(backbone, dtype=np.float32)
        aux = (self.W_ca.detach().cpu().numpy() @ cs).astype(np.float32)
        n = min(len(backbone), len(aux))
        return (backbone[:n] * 0.7 + aux[:n] * 0.3).astype(np.float32)
    
    def stdp_update(self, pre_state: np.ndarray, post_activity: np.ndarray, dt: float = 1.0):
        """脉冲时序依赖可塑性更新"""
        pre = pre_state.astype(np.float32)
        post = post_activity.astype(np.float32)
        
        self.pre_trace = self.pre_trace * np.exp(-dt/self.tau_pre) + pre
        self.post_trace = self.post_trace * np.exp(-dt/self.tau_post) + post
        
        delta_W = np.zeros((self.action_dim, self.cognitive_dim), dtype=np.float32)

        for i in range(self.action_dim):
            if post[i] > 0:
                delta_W[i, :] = self.A_plus * self.pre_trace
            else:
                for j in range(self.cognitive_dim):
                    if pre[j] > 0:
                        delta_W[i, j] = -self.A_minus * self.post_trace[i]

        with torch.no_grad():
            self.W_ca.data += self.lr * torch.from_numpy(delta_W)
            self.W_ca.data.clamp_(-0.5, 0.5)
        self._sync_policy_from_ca()
    
    def learn_from_feedback(self, cognitive_state: np.ndarray, 
                           action: int, reward: float,
                           next_cognitive_state: np.ndarray):
        """从反馈中学习"""
        action_activity = np.zeros(self.action_dim, dtype=np.float32)
        action_activity[action] = 1.0
        
        self.stdp_update(cognitive_state, action_activity)
        
        predicted_next = self.predict_next_state(cognitive_state, action)
        prediction_error = np.mean((next_cognitive_state - predicted_next) ** 2)
        self.prediction_error = 0.9 * self.prediction_error + 0.1 * prediction_error
        
        self.replay_buffer.append(Experience(
            state=cognitive_state,
            action=action,
            reward=reward,
            next_state=next_cognitive_state,
            done=False,
            timestamp=time.time()
        ))
        
        self.total_reward += reward
    
    def predict_next_state(self, state: np.ndarray, action: int) -> np.ndarray:
        """预测下一状态 - 简化的世界模型"""
        action_code = np.zeros(self.action_dim, dtype=np.float32)
        action_code[action] = 1.0
        
        combined = np.concatenate([state.astype(np.float32), action_code])
        
        pred_dim = min(len(combined), self.cognitive_dim)
        return combined[:pred_dim].astype(np.float32)
    
    def replay_learning(self, batch_size: int = 16):
        """经验回放学习 - 巩固重要经验"""
        if len(self.replay_buffer) < batch_size:
            return
            
        indices = np.random.choice(len(self.replay_buffer), batch_size, replace=False)
        
        for idx in indices:
            exp = self.replay_buffer[idx]
            
            lr_boost = 1.0 + exp.reward * 2.0
            
            action_activity = np.zeros(self.action_dim, dtype=np.float32)
            action_activity[exp.action] = 1.0
            
            self.pre_trace = self.pre_trace * np.exp(-1/self.tau_pre) + exp.state
            self.post_trace = self.post_trace * np.exp(-1/self.tau_post) + action_activity
            
            delta_W = np.zeros((self.action_dim, self.cognitive_dim), dtype=np.float32)
            for i in range(self.action_dim):
                if action_activity[i] > 0:
                    delta_W[i, :] = self.A_plus * self.pre_trace * lr_boost
                else:
                    for j in range(self.cognitive_dim):
                        if exp.state[j] > 0:
                            delta_W[i, j] = -self.A_minus * self.post_trace[i] * lr_boost

            with torch.no_grad():
                self.W_ca.data += self.lr * torch.from_numpy(delta_W)

        with torch.no_grad():
            self.W_ca.data.clamp_(-0.5, 0.5)
        self._sync_policy_from_ca()
    
    def get_metrics(self) -> Dict[str, Any]:
        """获取学习指标"""
        return {
            'prediction_error': float(self.prediction_error),
            'avg_reward': float(self.total_reward / max(1, self.episode_count)),
            'weight_mean': float(np.mean(self.W_ca.detach().cpu().numpy())),
            'weight_std': float(np.std(self.W_ca.detach().cpu().numpy())),
            'buffer_size': len(self.replay_buffer)
        }
    
    def end_episode(self):
        """结束一个episode"""
        self.episode_count += 1


__all__ = [
    'FeedbackLearningSystem',
]

import torch
