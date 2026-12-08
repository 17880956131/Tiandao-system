# -*- coding: utf-8 -*-
"""信息几何工具箱 — Fisher信息矩阵、KL散度、自然梯度、统计流形

在天道系统中的应用:
  Fisher信息矩阵  → 度量认知矩阵在不同状态下的信息量, 识别"信息丰富"区域
  KL散度          → 比较两时刻认知状态差异, 触发反思/天眼记录
  自然梯度        → 更新参数时遵循信息几何方向, 防灾难性遗忘
  统计流形        → 将认知状态视为流形上的点, 测地线=最平滑状态过渡
  认知跃迁检测    → KL超过阈值→标记为"认知跃迁"

核心数学:
  Fisher: F = E[∇log p(x|θ) · ∇log p(x|θ)^T] ≈ J^T @ J / N
  自然梯度: θ_new = θ - η · F^{-1} · ∇L
  KL散度:  D_KL(P||Q) = Σ p_i · log(p_i / q_i)
  测地线:  γ(t) = exp_p(t · v)  在流形上以恒定速度移动
  海森矩阵: H ≈ J^T @ J (高斯-牛顿近似)

与现有 information_theory.py 的关系:
  现有: calculate_kl_divergence(p_list, q_list) — 简单离散KL
  新增: 完整的Fisher信息矩阵 + 自然梯度 + 统计流形 + 认知跃迁分析
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("InfoGeometry")


EPS = 1e-8

from common.L1_0_definitions.types.cognitive.info_geometry_types import (
    GeodesicPath,
    CognitiveTransition,
)


class InformationGeometry(BaseModule):
    """信息几何核心 — 认知状态空间的黎曼度量

    将认知矩阵的高维状态空间视为统计流形,
    提供几何变换和度量工具。
    """

    def __init__(self, state_dim: int = 256):
        self.state_dim = state_dim
        self._prev_state: Optional[np.ndarray] = None
        self._state_history: List[np.ndarray] = []
        self._transition_history: List[CognitiveTransition] = []
        self._fisher_cache: Optional[np.ndarray] = None
        self._fisher_diag: Optional[np.ndarray] = None
        self._step = 0
        self._kl_threshold = 0.15
        self._fisher_damping = 0.001

    def kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """KL散度 D_KL(P||Q)

        先将输入归一化为概率分布, 再计算。
        支持任意维度输入。
        """
        p_flat = p.ravel().astype(np.float64)
        q_flat = q.ravel().astype(np.float64)

        p_pos = np.maximum(p_flat, EPS)
        q_pos = np.maximum(q_flat, EPS)

        p_norm = p_pos / (p_pos.sum() + EPS)
        q_norm = q_pos / (q_pos.sum() + EPS)

        kl = p_norm @ (np.log(p_norm + EPS) - np.log(q_norm + EPS))
        return max(0.0, float(kl))

    def js_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """Jensen-Shannon散度 — KL的对称平滑版本"""
        p_flat = p.ravel().astype(np.float64) + EPS
        q_flat = q.ravel().astype(np.float64) + EPS
        p_norm = p_flat / p_flat.sum()
        q_norm = q_flat / q_flat.sum()
        m = 0.5 * (p_norm + q_norm)
        js = 0.5 * float(p_norm @ (np.log(p_norm) - np.log(m))) + \
             0.5 * float(q_norm @ (np.log(q_norm) - np.log(m)))
        return max(0.0, js)

    def compute_fisher_information(self,
                                    state: np.ndarray,
                                    jacobian: np.ndarray = None,
                                    use_empirical: bool = True
                                    ) -> Tuple[np.ndarray, np.ndarray]:
        """计算费舍尔信息矩阵 (FIM)

        Args:
            state: 当前状态向量
            jacobian: [N, dim] 雅可比矩阵 (若有)
            use_empirical: True→高斯-牛顿近似 F≈J^T@J/N,
                          False→从参数幅度估计

        Returns:
            (FIM_full, FIM_diagonal)
        """
        s = state.ravel().astype(np.float32)[:self.state_dim]

        if jacobian is not None and use_empirical:
            J = np.atleast_2d(jacobian).astype(np.float32)
            J = J[:, :self.state_dim]
            N = max(J.shape[0], 1)
            F = (J.T @ J) / N
        else:
            importance = np.abs(s) + 0.01
            F = np.diag(importance)
            F = F + self._fisher_damping * np.eye(len(s))

        F = F + self._fisher_damping * np.eye(F.shape[0])
        F = (F + F.T) * 0.5

        F_diag = np.diag(F).copy()
        F_diag = np.maximum(F_diag, EPS)

        self._fisher_cache = F
        self._fisher_diag = F_diag

        return F, F_diag

    def natural_gradient(self, gradient: np.ndarray,
                          state: np.ndarray,
                          jacobian: np.ndarray = None) -> np.ndarray:
        """自然梯度: ∇_nat = F^{-1} @ ∇

        自然梯度在参数空间的黎曼度量下进行归一化,
        避免大参数变革导致的知识覆盖(防灾难性遗忘)。

        Args:
            gradient: 原始梯度 [dim]
            state: 当前状态 (用于计算FIM)
            jacobian: 可选雅可比

        Returns:
            自然梯度 [dim]
        """
        g = gradient.ravel().astype(np.float32)[:self.state_dim]

        F, F_diag = self.compute_fisher_information(state, jacobian)

        if self.state_dim <= 128:
            try:
                F_inv = np.linalg.inv(F)
                nat_grad = F_inv @ g
            except np.linalg.LinAlgError as e:
                logger.warning("natural_gradient 执行失败: %s", e)
                nat_grad = g / (F_diag + EPS)
        else:
            nat_grad = g / (F_diag + EPS)

        return nat_grad.astype(np.float32)

    def natural_gradient_update(self, params: np.ndarray,
                                 gradient: np.ndarray,
                                 state: np.ndarray,
                                 learning_rate: float = 0.01) -> np.ndarray:
        """自然梯度更新一步

        Returns:
            更新后的参数
        """
        nat_grad = self.natural_gradient(gradient, state)
        return params.ravel() - learning_rate * nat_grad

    def geodesic_distance(self, p: np.ndarray, q: np.ndarray) -> float:
        """统计流形上的测地线距离

        使用JS散度的平方根作为黎曼距离的近似:
        d(p,q) ≈ √(8 · JS(p||q))
        """
        js = self.js_divergence(p, q)
        return float(np.sqrt(max(8.0 * js, 0.0)))

    def geodesic_path(self, p: np.ndarray, q: np.ndarray,
                       num_steps: int = 10) -> GeodesicPath:
        """沿统计流形生成测地线路径

        在黎曼空间中沿 log-map 和 exp-map 插值。
        对于小尺度变化, 使用线性插值作为测地线的近似。

        Returns:
            GeodesicPath (包含路径上所有中间点)
        """
        p_flat = p.ravel().astype(np.float32)
        q_flat = q.ravel().astype(np.float32)

        if len(p_flat) < len(q_flat):
            p_flat = np.pad(p_flat, (0, len(q_flat) - len(p_flat)))
        elif len(q_flat) < len(p_flat):
            q_flat = np.pad(q_flat, (0, len(p_flat) - len(q_flat)))

        path = []
        for t in range(num_steps + 1):
            alpha = t / max(num_steps, 1)

            exp_alpha = (np.exp(alpha) - 1) / (np.e - 1)
            v = q_flat - p_flat

            midpoint = p_flat + exp_alpha * v

            noise_scale = 0.02 * np.sin(np.pi * alpha)
            midpoint += noise_scale * np.random.randn(*midpoint.shape).astype(
                np.float32)

            path.append(midpoint.copy())

        path_array = np.stack(path, axis=0)
        velocity = v
        curvature = float(np.linalg.norm(
            path[-1] - 2 * path[len(path) // 2] + path[0]))
        dist = self.geodesic_distance(p_flat, q_flat)

        return GeodesicPath(
            start_point=p_flat,
            end_point=q_flat,
            path=path_array,
            step_length=dist / max(num_steps, 1),
            total_steps=num_steps + 1,
            velocity=velocity,
            curvature=round(curvature, 6),
        )

    def compute_state_entropy(self, state: np.ndarray) -> float:
        """计算状态的信息熵 — 量化状态的不确定性"""
        s = state.ravel().astype(np.float64)
        s_abs = np.abs(s) + EPS
        s_norm = s_abs / s_abs.sum()
        entropy = -float(np.sum(s_norm * np.log(s_norm + EPS)))
        return entropy

    def fisher_information_density(self, state: np.ndarray) -> float:
        """费舍尔信息密度 — 量化状态的"信息丰富度"

        高密度 → 状态信息丰富 → 值得分配更多计算资源
        """
        s = state.ravel().astype(np.float32)[:self.state_dim]
        F, F_diag = self.compute_fisher_information(s)
        log_det = float(np.sum(np.log(F_diag + EPS)))
        return log_det / max(len(F_diag), 1)

    def track_state(self, state: np.ndarray) -> Optional[CognitiveTransition]:
        """追踪认知状态变化, 检测认知跃迁

        每步计算当前状态与前一步的KL散度,
        若超过阈值则标记为"认知跃迁"。

        Returns:
            CognitiveTransition | None
        """
        self._step += 1
        s = state.ravel().astype(np.float32)[:self.state_dim]

        transition = None
        if self._prev_state is not None:
            kl = self.kl_divergence(s, self._prev_state)
            is_transition = kl > self._kl_threshold

            if is_transition:
                js = self.js_divergence(s, self._prev_state)
                geo_dist = self.geodesic_distance(s, self._prev_state)

                notes = []
                if kl > 0.5:
                    notes.append("大幅认知跃迁: KL=%.3f" % kl)
                if kl > 1.0:
                    notes.append("剧烈概念转变")

                transition = CognitiveTransition(
                    step=self._step,
                    kl_divergence=round(float(kl), 6),
                    is_transition=True,
                    state_before=self._prev_state.copy(),
                    state_after=s.copy(),
                    significance=round(
                        max(kl, geo_dist) / (1.0 + max(kl, geo_dist)), 4),
                    notes=notes,
                )
                self._transition_history.append(transition)

            if kl > 2.0:
                logger.warning(
                    "极端认知跃迁检测: step=%d KL=%.3f", self._step, kl)

        self._prev_state = s.copy()
        self._state_history.append(s.copy())
        if len(self._state_history) > 500:
            self._state_history.pop(0)

        return transition

    def compute_manifold_curvature(self, states: List[np.ndarray]) -> float:
        """计算统计流形上的曲率 — 反映学习难度

        轨迹弯曲度越大 → 学习越困难 → 需要更大的模型容量。
        通过三状态差分估计黎曼曲率。

        Returns:
            曲率标量 (0 = 平坦, 越大越弯曲)
        """
        if len(states) < 3:
            return 0.0

        d1 = self.geodesic_distance(states[0], states[1])
        d2 = self.geodesic_distance(states[1], states[2])
        d_total = self.geodesic_distance(states[0], states[2])

        detour = d1 + d2 - d_total
        curvature = detour / max(d1 + d2, EPS)
        return float(np.clip(curvature, 0.0, 1.0))

    def get_transition_stats(self) -> Dict[str, Any]:
        transitions = self._transition_history[-50:]
        if not transitions:
            return {"total_transitions": 0, "avg_kl": 0.0,
                    "recency": "none"}

        kl_values = [t.kl_divergence for t in transitions]
        avg_kl = float(np.mean(kl_values))
        max_kl = float(np.max(kl_values))
        recent_3 = sum(
            1 for t in transitions[-3:] if t.is_transition)

        return {
            "total_transitions": len(self._transition_history),
            "recent_transitions": len(transitions),
            "avg_kl": round(avg_kl, 4),
            "max_kl": round(max_kl, 4),
            "recent_density": recent_3,
            "significance": round(
                float(np.mean([t.significance for t in transitions]))
                if transitions else 0.0, 4),
        }

    def compute_fisher_weighted_attention(self,
                                           gradients: Dict[str, np.ndarray],
                                           state: np.ndarray
                                           ) -> Dict[str, float]:
        """基于费舍尔信息计算各梯度分量的注意力权重

        信息丰富(高FIM)的维度 → 更多注意力资源

        Returns:
            {name: attention_weight}
        """
        _, F_diag = self.compute_fisher_information(state)
        total_info = float(np.sum(F_diag))

        weights = {}
        for name, grad in gradients.items():
            g = grad.ravel().astype(np.float32)[:self.state_dim]
            if len(g) < len(F_diag):
                g = np.pad(g, (0, len(F_diag) - len(g)))
            info_sum = float(
                np.sum(F_diag[:len(g)] * np.abs(g)) / max(total_info, EPS))
            weights[name] = round(info_sum, 4)

        total = sum(weights.values()) + EPS
        weights = {k: round(v / total, 4) for k, v in weights.items()}
        return weights

    def get_params(self) -> Dict[str, Any]:
        return {
            "state_dim": self.state_dim,
            "kl_threshold": self._kl_threshold,
            "fisher_damping": self._fisher_damping,
            "step": self._step,
        }

    def set_params(self, params: Dict[str, Any]):
        if "kl_threshold" in params:
            self._kl_threshold = params["kl_threshold"]
        if "fisher_damping" in params:
            self._fisher_damping = params["fisher_damping"]

    def reset(self):
        self._prev_state = None
        self._state_history.clear()
        self._transition_history.clear()
        self._fisher_cache = None
        self._step = 0
