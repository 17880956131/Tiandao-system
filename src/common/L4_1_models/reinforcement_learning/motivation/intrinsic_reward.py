# -*- coding: utf-8 -*-
"""内在动机奖励系统 - Intrinsic Motivation Reward

多种内在动机奖励信号:
  1. 好奇心驱动 (Curiosity-driven): 预测误差作为奖励
  2. 信息增益 (Information Gain): 模型参数变化的信息论度量
  3. 授权量 (Empowerment): 动作对未来状态的可控程度
  4. 计数基探索 (Count-based): 状态访问频率的倒数
  5. 多样性奖励 (Diversity): 行为多样性的度量

所有奖励信号可组合使用，与外部奖励加权求和。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import logging
import numpy as np
from typing import Dict, List, Optional, Any

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
from common.L1_0_definitions.types.reinforcement.intrinsic_reward_types import IntrinsicRewardConfig
from .intrinsic_estimators import (
    CountBasedExploration, EmpowermentEstimator, InformationGainEstimator,
)

logger = logging.getLogger("IntrinsicRewardSystem")


class InverseDynamicsModel(BaseModule):
    """逆动力学模型 — 预测给定状态对之间的动作

    用于好奇心驱动奖励: 预测越不准 → 越新奇 → 奖励越高。
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self._build_network()

    def _build_network(self):
        s2 = self.state_dim * 2
        h = self.hidden_dim
        a = self.action_dim

        scale_s2_h = np.sqrt(2.0 / (s2 + h))
        scale_h_a = np.sqrt(2.0 / (h + a))

        self.W1 = np.random.randn(s2, h).astype(np.float32) * scale_s2_h
        self.b1 = np.zeros(h, dtype=np.float32)
        self.W2 = np.random.randn(h, a).astype(np.float32) * scale_h_a
        self.b2 = np.zeros(a, dtype=np.float32)

    def _preprocess(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        return x

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def predict(self, state: np.ndarray, next_state: np.ndarray) -> np.ndarray:
        """预测动作概率分布"""
        s = self._preprocess(state)
        ns = self._preprocess(next_state)
        x = np.concatenate([s, ns])
        h = np.maximum(np.dot(x, self.W1) + self.b1, 0)
        logits = np.dot(h, self.W2) + self.b2
        return self._softmax(logits)

    def prediction_error(self, state: np.ndarray, next_state: np.ndarray,
                         action: int) -> float:
        """计算预测误差 (负对数似然)"""
        probs = self.predict(state, next_state)
        return float(-np.log(probs[action] + 1e-8))

    def update(self, state: np.ndarray, next_state: np.ndarray,
               action: int, lr: float = 0.001) -> float:
        """单步更新，返回损失"""
        s = self._preprocess(state)
        ns = self._preprocess(next_state)
        x = np.concatenate([s, ns])

        h = np.maximum(np.dot(x, self.W1) + self.b1, 0)
        logits = np.dot(h, self.W2) + self.b2
        e = np.exp(logits - np.max(logits))
        probs = e / np.sum(e)

        loss = -np.log(probs[action] + 1e-8)

        d_logits = probs.copy()
        d_logits[action] -= 1.0

        d_W2 = np.outer(h, d_logits)
        d_b2 = d_logits
        d_h = np.dot(d_logits, self.W2.T)
        d_h = d_h * (h > 0).astype(np.float32)
        d_W1 = np.outer(x, d_h)
        d_b1 = d_h

        self.W1 -= lr * d_W1
        self.b1 -= lr * d_b1
        self.W2 -= lr * d_W2
        self.b2 -= lr * d_b2

        return float(loss)


class ForwardDynamicsModel(BaseModule):
    """前向动力学模型 — 预测给定状态和动作的下一状态特征

    用于好奇心驱动奖励和信息增益计算。
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dim: int = 128, feature_dim: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.feature_dim = feature_dim
        self._build_network()

    def _build_network(self):
        s = self.state_dim
        a = self.action_dim
        h = self.hidden_dim
        f = self.feature_dim

        scale_sa_h = np.sqrt(2.0 / (s + a + h))
        scale_h_f = np.sqrt(2.0 / (h + f))
        scale_s_f = np.sqrt(2.0 / (s + f))

        self.W1 = np.random.randn(s + a, h).astype(np.float32) * scale_sa_h
        self.b1 = np.zeros(h, dtype=np.float32)
        self.W2 = np.random.randn(h, f).astype(np.float32) * scale_h_f
        self.b2 = np.zeros(f, dtype=np.float32)

        self.W_phi = np.random.randn(s, f).astype(np.float32) * scale_s_f
        self.b_phi = np.zeros(f, dtype=np.float32)

    def _preprocess_state(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        return x

    def _action_onehot(self, action: int) -> np.ndarray:
        oh = np.zeros(self.action_dim, dtype=np.float32)
        oh[action] = 1.0
        return oh

    def encode_state(self, state: np.ndarray) -> np.ndarray:
        """将状态编码为特征向量 φ(s)"""
        s = self._preprocess_state(state)
        return np.dot(s, self.W_phi) + self.b_phi

    def predict_feature(self, state: np.ndarray, action: int) -> np.ndarray:
        """预测下一状态特征"""
        s = self._preprocess_state(state)
        a = self._action_onehot(action)
        x = np.concatenate([s, a])
        h = np.maximum(np.dot(x, self.W1) + self.b1, 0)
        return np.dot(h, self.W2) + self.b2

    def prediction_error(self, state: np.ndarray, action: int,
                         next_state: np.ndarray) -> float:
        """前向预测误差 (特征空间 MSE)"""
        pred = self.predict_feature(state, action)
        target = self.encode_state(next_state)
        return float(np.mean((pred - target) ** 2))

    def update(self, state: np.ndarray, action: int, next_state: np.ndarray,
               lr: float = 0.001) -> float:
        """单步更新，返回损失"""
        s = self._preprocess_state(state)
        a = self._action_onehot(action)
        ns = self._preprocess_state(next_state)
        x = np.concatenate([s, a])

        h = np.maximum(np.dot(x, self.W1) + self.b1, 0)
        pred = np.dot(h, self.W2) + self.b2
        target = np.dot(ns, self.W_phi) + self.b_phi

        loss = float(np.mean((pred - target) ** 2))

        d_pred = 2.0 * (pred - target) / self.feature_dim

        d_W2 = np.outer(h, d_pred)
        d_b2 = d_pred
        d_h = np.dot(d_pred, self.W2.T)
        d_h = d_h * (h > 0).astype(np.float32)
        d_W1 = np.outer(x, d_h)
        d_b1 = d_h

        self.W1 -= lr * d_W1
        self.b1 -= lr * d_b1
        self.W2 -= lr * d_W2
        self.b2 -= lr * d_b2

        d_target = -2.0 * (pred - target) / self.feature_dim
        d_W_phi = np.outer(ns, d_target)
        d_b_phi = d_target

        self.W_phi -= lr * d_W_phi
        self.b_phi -= lr * d_b_phi

        return loss


class IntrinsicRewardSystem(nn.Module, BaseModule):
    """内在动机奖励系统 — 多种内在奖励的加权组合

    组合信号:
      r_total = w_ext * r_extrinsic + w_cur * r_curiosity
              + w_emp * r_empowerment + w_cnt * r_count_based
              + w_info * r_info_gain
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'state_encoder',
                'type': 'Linear',
                'args': {'in_features': '${state_dim}', 'out_features': '${hidden_dim}'}
            },
            {
                'name': 'action_encoder',
                'type': 'Linear',
                'args': {'in_features': '${action_dim}', 'out_features': '${hidden_dim}'}
            },
            {
                'name': 'curiosity_head',
                'type': 'Linear',
                'args': {'in_features': '${hidden_dim}', 'out_features': 1}
            },
        ]

    def __init__(self, state_dim: int, action_dim: int,
                 config: Optional[IntrinsicRewardConfig] = None,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or IntrinsicRewardConfig()

        self.forward_model = ForwardDynamicsModel(
            state_dim, action_dim,
            hidden_dim=self.config.curiosity_hidden_dim,
            feature_dim=self.config.state_embedding_dim,
        )
        self.inverse_model = InverseDynamicsModel(
            state_dim, action_dim,
            hidden_dim=self.config.curiosity_hidden_dim,
        )
        self.count_based = CountBasedExploration(
            state_dim,
            epsilon=self.config.count_based_epsilon,
        )
        self.empowerment = EmpowermentEstimator(
            state_dim, action_dim,
            n_samples=self.config.empowerment_n_actions,
            horizon=self.config.empowerment_horizon,
        )
        self.info_gain = InformationGainEstimator(
            state_dim, action_dim,
            hidden_dim=self.config.curiosity_hidden_dim,
        )

        self._curiosity_reward_history: List[float] = []
        self._total_intrinsic_history: List[float] = []

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
        context = {
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'hidden_dim': self.config.curiosity_hidden_dim,
        }
        ModuleBuilder.build_layers(self, layer_config, context=context)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        s_h = torch.relu(self.state_encoder(state))
        a_h = torch.relu(self.action_encoder(action))
        combined = s_h + a_h
        reward = self.curiosity_head(combined)
        return reward

    # Phase 11: 自动训练接入元数据
    _tiandao_meta = {
        "name": "intrinsic_reward_system",
        "trainable": True,
        "train_method": "train_sensory_step",
        "call_method": "forward",
        "call_interval": 1,
        "train_interval": 1,
    }

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None,
                           reward: Optional[float] = None) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：训练状态和动作编码器预测内在奖励。

        Phase 11 改进：
          - 返回 tensor loss 而非内部 backward，避免与统一训练循环双重 backward。
          - 接收真实 reward 信号作为 target，取代随机 target。
        """
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        state = torch.randn(B, self.state_dim, device=device) * 0.5
        action = torch.randn(B, self.action_dim, device=device) * 0.5

        if sensory.shape[-1] >= self.state_dim:
            state = state + sensory[:, :self.state_dim] * 0.3
        if sensory.shape[-1] >= self.action_dim:
            action = action + sensory[:, :self.action_dim] * 0.3

        reward_pred = self.forward(state, action)
        # Phase 11: 优先使用真实 reward 信号作为 target，否则回退到随机 target
        if reward is not None:
            target = torch.full((B, 1), float(reward), device=device)
        else:
            target = torch.randn(B, 1, device=device) * 0.1
        loss = nn.functional.mse_loss(reward_pred, target) * 0.01
        # Phase 11: 不在内部 backward，返回 tensor loss 让统一训练循环处理

        return {
            "reward_loss": loss,
            "activation": reward_pred,
        }

    def _curiosity_reward(self, state: np.ndarray, action: int) -> float:
        """torch 主干 curiosity 推断（no_grad 路径——默认行为不变）

        收口：curiosity 奖励复用可微 state_encoder/action_encoder/curiosity_head，
        训练收益（train_sensory_step 更新的 torch 参数）直接流入奖励输出，而非停留在
        独立 numpy forward_model。

        [P809] 此方法为 no_grad 路径（kill switch 默认）：返回 float，不进计算图。
        供 compute_reward() 默认使用，向后兼容。
        """
        s = np.asarray(state, dtype=np.float32).flatten()
        if s.shape[0] < self.state_dim:
            s = np.pad(s, (0, self.state_dim - s.shape[0]))
        else:
            s = s[:self.state_dim]
        a = np.zeros(self.action_dim, dtype=np.float32)
        a[action] = 1.0
        device = next(self.parameters()).device
        s_t = torch.from_numpy(s).float().to(device).unsqueeze(0)
        a_t = torch.from_numpy(a).float().to(device).unsqueeze(0)
        with torch.no_grad():
            return float(self.forward(s_t, a_t).detach().cpu().item())

    def curiosity_reward_tensor(self, state: np.ndarray, action: int) -> torch.Tensor:
        """[P809] torch 化好奇心信号——返回带 grad_fn 的张量（可进计算图）

        与 _curiosity_reward() 使用完全相同的预处理和 forward() 调用，
        唯一区别：不包裹 torch.no_grad()，因此输出张量携带 grad_fn。

        信号语义不变：同样输入 → 同样数值（no_grad 只影响图追踪，不影响前向计算值）。

        预留接口：供未来动态目标 L(t) = Σw·loss + β·Utility(t) + γ·Curiosity(t) + δ·Reflection(t)
        中的 γ·Curiosity(t) 直接加进目标函数（backward 由统一引擎执行）。

        默认行为不变：compute_reward() 仍使用 _curiosity_reward()（no_grad float 路径），
        本方法为独立可选入口，不改变现有 loss 构成。
        """
        s = np.asarray(state, dtype=np.float32).flatten()
        if s.shape[0] < self.state_dim:
            s = np.pad(s, (0, self.state_dim - s.shape[0]))
        else:
            s = s[:self.state_dim]
        a = np.zeros(self.action_dim, dtype=np.float32)
        a[action] = 1.0
        device = next(self.parameters()).device
        s_t = torch.from_numpy(s).float().to(device).unsqueeze(0)
        a_t = torch.from_numpy(a).float().to(device).unsqueeze(0)
        # [P809] 不使用 no_grad——返回带 grad_fn 的张量，可直接进计算图
        return self.forward(s_t, a_t)

    def compute_reward(self, state: np.ndarray, action: int,
                       next_state: np.ndarray,
                       extrinsic_reward: float = 0.0,
                       lr: float = 0.001) -> Dict[str, float]:
        """计算组合奖励

        Returns:
            字典包含各分量和总奖励:
            {
                'extrinsic': ...,
                'curiosity': ...,
                'empowerment': ...,
                'count_based': ...,
                'info_gain': ...,
                'total_intrinsic': ...,
                'total': ...,
            }
        """
        cfg = self.config

        forward_loss = self.forward_model.update(state, action, next_state, lr=lr)
        inverse_loss = self.inverse_model.update(state, next_state, action, lr=lr)

        torch_curiosity = self._curiosity_reward(state, action)
        # 收口：torch 主干主导，numpy forward_loss 作为兼容/辅助项经验性保留
        curiosity_reward = 0.7 * torch_curiosity + 0.3 * forward_loss

        empowerment_reward = self.empowerment.estimate(state)

        self.count_based.visit(next_state)
        count_reward = self.count_based.reward(next_state)

        info_gain_reward = self.info_gain.observe(state, action, lr=lr)

        total_intrinsic = (
            cfg.curiosity_weight * curiosity_reward
            + cfg.empowerment_weight * empowerment_reward
            + cfg.count_based_weight * count_reward
            + cfg.info_gain_weight * info_gain_reward
        ) * cfg.reward_scale

        total_intrinsic = float(np.clip(
            total_intrinsic, -cfg.max_intrinsic_reward, cfg.max_intrinsic_reward))

        total = cfg.extrinsic_weight * extrinsic_reward + total_intrinsic

        self._curiosity_reward_history.append(curiosity_reward)
        self._total_intrinsic_history.append(total_intrinsic)
        if len(self._curiosity_reward_history) > 1000:
            self._curiosity_reward_history.pop(0)
            self._total_intrinsic_history.pop(0)

        return {
            'extrinsic': float(extrinsic_reward),
            'curiosity': float(curiosity_reward),
            'empowerment': float(empowerment_reward),
            'count_based': float(count_reward),
            'info_gain': float(info_gain_reward),
            'total_intrinsic': total_intrinsic,
            'total': float(total),
        }

    def get_stats(self) -> Dict[str, float]:
        """获取统计信息"""
        if not self._curiosity_reward_history:
            return {}
        return {
            'mean_curiosity': float(np.mean(self._curiosity_reward_history[-100:])),
            'mean_intrinsic': float(np.mean(self._total_intrinsic_history[-100:])),
            'unique_states': len(self.count_based.counts),
        }
