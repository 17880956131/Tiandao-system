# -*- coding: utf-8 -*-
"""信息几何感知认知优化器 — 用自然梯度替代普通梯度更新认知矩阵

核心替换:
  旧: params = params - learning_rate * raw_gradient
  新: params = params - learning_rate * F^{-1} @ raw_gradient

收益:
  1. 防灾难性遗忘 — Fisher重要性高的参数更新幅度更小
  2. 更新稳定性 — 自然梯度的方向遵循参数空间的黎曼度量
  3. 认知跃迁感知 — 集成KL散度监测, 发现"学到了新东西"
  4. 信息量指导 — Fisher密度高的区域获得更多计算资源

与现有梯度系统(feature_time_gradient)的关系:
  feature_time_gradient: 管理梯度范数、方向、学习阶段
  info_geo_optimizer:    在上述基础上加统计流形 + 自然梯度预处理
                        两者配合使用, 非替代关系
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.cognitive.info.geometry import (
    InformationGeometry, CognitiveTransition, GeodesicPath)

logger = logging.getLogger("InfoGeoOptimizer")


class InfoGeoOptimizer(BaseModule):
    """信息几何认知优化器 — 统计流形上的参数更新

    与认知矩阵配合:
      - 每次参数更新前, 计算自然梯度方向
      - 追踪状态演化 → 检测认知跃迁 → 日志记录
      - Fisher密度 → 指导注意力分配
    """

    def __init__(self, state_dim: int = 256,
                 learning_rate: float = 0.01,
                 kl_threshold: float = 0.15,
                 fisher_damping: float = 0.001,
                 momentum: float = 0.9):
        self.state_dim = state_dim
        self.base_lr = learning_rate
        self.momentum = momentum

        self._geometry = InformationGeometry(state_dim)
        self._geometry._kl_threshold = kl_threshold
        self._geometry._fisher_damping = fisher_damping

        self._velocity: Optional[np.ndarray] = None
        self._step = 0
        self._loss_history: deque = deque(maxlen=100)
        self._grad_norm_history: deque = deque(maxlen=100)

    def step(self, params: np.ndarray, gradient: np.ndarray,
              state: np.ndarray = None,
              jacobian: np.ndarray = None) -> np.ndarray:
        """单步优化: 自然梯度更新

        Args:
            params: 当前参数 [dim]
            gradient: 原始梯度 [dim]
            state: 当前认知状态 [dim] (用于Fisher计算)
            jacobian: 可选雅可比 [N, dim]

        Returns:
            更新后的参数 [dim]
        """
        self._step += 1

        g = gradient.ravel().astype(np.float32)[:self.state_dim]
        p = params.ravel().astype(np.float32)[:self.state_dim]

        if state is None:
            state = p.copy()

        nat_grad = self._geometry.natural_gradient(
            gradient, state, jacobian)

        if self._velocity is None:
            self._velocity = np.zeros_like(nat_grad)
        self._velocity = (self.momentum * self._velocity
                           + (1 - self.momentum) * nat_grad)

        new_params = p - self.base_lr * self._velocity

        grad_norm = float(np.linalg.norm(g))
        nat_grad_norm = float(np.linalg.norm(self._velocity))
        self._grad_norm_history.append(grad_norm)

        self._geometry.track_state(new_params)

        if self._step % 20 == 0:
            logger.debug(
                "InfoGeo step=%d grad_norm=%.4f nat_grad_norm=%.4f lr=%.4f",
                self._step, grad_norm, nat_grad_norm, self.base_lr)

        return new_params.astype(np.float32)

    def step_adaptive(self, params: np.ndarray, gradient: np.ndarray,
                       loss: float, state: np.ndarray = None
                       ) -> Dict[str, Any]:
        """自适应步长优化 — 根据损失变化动态调整学习率

        Returns:
            {"params": ..., "lr": ..., "loss": ..., "transition": ...}
        """
        self._loss_history.append(loss)

        lr = self.base_lr
        if len(self._loss_history) >= 5:
            recent = list(self._loss_history)[-5:]
            if recent[-1] > np.mean(recent[:-1]):
                lr *= 0.8
            elif recent[-1] < 0.5 * np.mean(recent[:-1]):
                lr *= 1.1

        lr = np.clip(lr, self.base_lr * 0.1, self.base_lr * 3.0)

        g = gradient.ravel().astype(np.float32)[:self.state_dim]
        p = params.ravel().astype(np.float32)[:self.state_dim]
        if state is None:
            state = p.copy()

        nat_grad = self._geometry.natural_gradient(gradient, state)
        new_params = p - lr * nat_grad

        transition = self._geometry.track_state(new_params)

        return {
            "params": new_params.astype(np.float32),
            "lr": round(lr, 6),
            "loss": round(loss, 6),
            "grad_norm": round(float(np.linalg.norm(g)), 4),
            "nat_grad_norm": round(float(np.linalg.norm(nat_grad)), 4),
            "transition": (
                transition.is_transition if transition else False),
            "kl": round(transition.kl_divergence, 4) if transition else 0.0,
        }

    def compute_parameter_importance(self, params: np.ndarray
                                      ) -> np.ndarray:
        """基于Fisher信息计算每个参数的"重要性"

        重要性高的参数 → 更新时应更保守 (防止覆盖重要知识)
        重要性低的参数 → 更新时可以更大胆

        Returns:
            [dim] 重要性向量 (0~1)
        """
        _, F_diag = self._geometry.compute_fisher_information(
            params.ravel()[:self.state_dim])
        max_f = float(np.max(F_diag)) + self._geometry._fisher_damping
        importance = F_diag / max_f
        return np.clip(importance, 0.01, 1.0).astype(np.float32)

    def detect_cognitive_stagnation(self) -> Tuple[bool, float]:
        """检测认知停滞 — 梯度范数长期低于阈值则可能陷入局部最优"""
        if len(self._grad_norm_history) < 20:
            return False, 0.0
        recent = list(self._grad_norm_history)[-20:]
        avg = float(np.mean(recent))
        return avg < 1e-5, round(avg, 8)

    def get_stats(self) -> Dict[str, Any]:
        geo_stats = self._geometry.get_transition_stats()
        return {
            "step": self._step,
            "lr": self.base_lr,
            "grad_norm_avg": round(
                float(np.mean(list(self._grad_norm_history)))
                if self._grad_norm_history else 0.0, 6),
            "loss_avg": round(
                float(np.mean(list(self._loss_history)))
                if self._loss_history else 0.0, 6),
            "fisher_density": round(
                self._geometry.fisher_information_density(
                    self._velocity) if self._velocity is not None else 0.0, 4),
            **geo_stats,
        }

    def reset(self):
        self._velocity = None
        self._geometry.reset()
        self._loss_history.clear()
        self._grad_norm_history.clear()
        self._step = 0
