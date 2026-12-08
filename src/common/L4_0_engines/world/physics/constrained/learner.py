# -*- coding: utf-8 -*-
"""
物理约束自监督学习者 — 对标 EMMA 物理方程驱动的无标签学习
=============================================================

对标 EMMA 核心训练算法:

  EMMA 的关键创新:
    "学习不需要参数的标准答案，物理方程本身就是标准答案。
     损失 = 校准轨迹损失 + 参数约束损失
     将估算的参数代入物理方程 → RK4 仿真出预测轨迹 → 与观测轨迹对比→MSE"

  Tiandao 应用:
    世界模型的"物理一致性"内约束:
      认知状态演化 → RK4 仿真 → 与感知观测对比 → 自监督校正

  核心流程:
    1. 世界模型预测未来 N 步状态
    2. 基于物理方程 RK4 仿真比对预测轨迹
    3. 参数约束损失(正性/范围/单调性)
    4. 无标签端到端训练

  对标 EMMA 的损失函数结构:
    L_total = L_trajectory + L_param_constraint
    L_trajectory = MSE(observed_trajectory, rk4_simulated(params, observed))
    L_param_constraint = Σ ReLU(-param_i) + Σ ReLU(param_i - bound)
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class RK4Integrator(BaseModule):
    """4 阶龙格-库塔积分器 — 对标 EMMA 的 RK4 仿真

    EMMA 论文:
      "用 4 阶龙格-库塔积分器向前仿真出预测轨迹，
       比简单的欧拉法精度高得多，对刚性较强的系统尤为重要"
    """

    def __init__(self):
        self._step_count = 0

    def integrate(self, fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
                   y0: np.ndarray, params: np.ndarray,
                   t_span: float, dt: float = 0.03) -> np.ndarray:
        """RK4 积分

        Args:
            fn: 导数函数 f(y, params) → dy/dt
            y0: 初始状态
            params: 物理参数
            t_span: 总仿真时间
            dt: 步长 (对标 EMMA min(0.03, 1/fps))

        Returns:
            y_final: 最终状态
        """
        y = y0.astype(np.float64)
        t = 0.0
        steps = int(t_span / dt)
        dt_actual = t_span / max(steps, 1)

        for _ in range(steps):
            k1 = fn(y, params)
            k2 = fn(y + 0.5 * dt_actual * k1, params)
            k3 = fn(y + 0.5 * dt_actual * k2, params)
            k4 = fn(y + dt_actual * k3, params)

            y = y + (dt_actual / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt_actual
            self._step_count += 1

        return y.astype(np.float32)

    def integrate_trajectory(self,
                               fn: Callable,
                               y0: np.ndarray,
                               params: np.ndarray,
                               n_steps: int,
                               dt: float = 0.03) -> np.ndarray:
        """RK4 积分并返回完整轨迹

        Returns:
            Y: (n_steps+1, state_dim) 完整轨迹
        """
        y = y0.astype(np.float64)
        n = n_steps
        Y = np.zeros((n + 1, len(y0)), dtype=np.float32)
        Y[0] = y0

        for i in range(n):
            k1 = fn(y, params)
            k2 = fn(y + 0.5 * dt * k1, params)
            k3 = fn(y + 0.5 * dt * k2, params)
            k4 = fn(y + dt * k3, params)
            y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            Y[i + 1] = y.astype(np.float32)
            self._step_count += 1

        return Y

    def reset(self):
        self._step_count = 0


class PhysicsConstrainedLearner(BaseModule):
    """物理约束自监督学习者 — 对标 EMMA 零标签训练

    不需要参数真值标签，物理方程本身就是正确答案。

    用法:
      learner = PhysicsConstrainedLearner(
          physics_fn=my_physics_derivative,
          param_bounds=[(0.1, 10.0), (-1.0, 1.0), ...],
      )
      loss, metrics = learner.compute_loss(
          predicted_params, observed_trajectory, initial_state,
      )
    """

    def __init__(self,
                 physics_fn: Optional[Callable] = None,
                 param_bounds: Optional[List[Tuple[float, float]]] = None,
                 trajectory_weight: float = 0.8,
                 constraint_weight: float = 0.2,
                 observation_mask: Optional[np.ndarray] = None,
                 dt: float = 0.03,
                 max_sim_steps: int = 500):
        self._physics_fn = physics_fn
        self._param_bounds = param_bounds or []
        self._trajectory_weight = trajectory_weight
        self._constraint_weight = constraint_weight
        self._observation_mask = observation_mask  # 哪些状态是可观测的
        self._dt = dt
        self._max_sim_steps = max_sim_steps

        self._integrator = RK4Integrator()
        self._loss_history: deque = deque(maxlen=1000)
        self._step_count = 0

    def compute_loss(self,
                      predicted_params: np.ndarray,
                      observed_trajectory: np.ndarray,
                      initial_state: np.ndarray,
                      calibration_offsets: Optional[np.ndarray] = None
                      ) -> Dict[str, Any]:
        """计算物理约束损失 — 对标 EMMA 训练核心

        损失组成:
          1. L_trajectory: MSE(simulated, observed) — 只计算可观测维度
          2. L_constraint: 参数物理约束 (正性/范围内/单调性)

        Args:
            predicted_params: 模型预测的物理参数 (param_dim,)
            observed_trajectory: 观测轨迹 (T, state_dim)
            initial_state: 初始状态 (state_dim,)
            calibration_offsets: 各维度的校准偏移 (state_dim,) — 对标 EMMA 自动学习坐标偏移

        Returns:
            {total_loss, trajectory_loss, constraint_loss, metrics}
        """
        self._step_count += 1
        params = predicted_params.astype(np.float64)

        if self._physics_fn is None:
            return {"total_loss": 0.0, "note": "no physics_fn provided"}

        # 1. 轨迹仿真
        n_steps = min(len(observed_trajectory) - 1, self._max_sim_steps)
        if n_steps <= 0:
            return {"total_loss": 0.0, "note": "trajectory too short"}

        try:
            simulated = self._integrator.integrate_trajectory(
                self._physics_fn, initial_state, params,
                n_steps=n_steps, dt=self._dt,
            )
        except Exception as e:
            return {"total_loss": float("inf"), "error": str(e)}

        # 2. 校准轨迹损失 (对标 EMMA: 只有实际测量到的状态参与损失)
        if calibration_offsets is not None:
            simulated_calibrated = simulated + calibration_offsets
        else:
            simulated_calibrated = simulated

        if self._observation_mask is not None:
            obs_mask = self._observation_mask
            traj_loss = np.mean(
                (simulated_calibrated[:, obs_mask] -
                 observed_trajectory[:len(simulated_calibrated)][:, obs_mask]) ** 2
            )
        else:
            traj_loss = np.mean(
                (simulated_calibrated - observed_trajectory[:len(simulated_calibrated)]) ** 2
            )

        # 3. 参数约束损失 (对标 EMMA ReLU 惩罚)
        constraint_loss = self._compute_param_constraint_loss(params)

        total = (self._trajectory_weight * float(traj_loss) +
                 self._constraint_weight * float(constraint_loss))

        self._loss_history.append(float(total))

        return {
            "total_loss": float(total),
            "trajectory_loss": float(traj_loss),
            "constraint_loss": float(constraint_loss),
            "simulated_shape": simulated.shape,
            "n_sim_steps": n_steps,
        }

    def train_step(self,
                    predicted_params: np.ndarray,
                    observed_trajectory: np.ndarray,
                    initial_state: np.ndarray,
                    lr: float = 0.01) -> Dict[str, Any]:
        """单步训练 — 有限差分数值梯度

        对标 EMMA 端到端训练，但使用数值梯度。
        """
        result = self.compute_loss(
            predicted_params, observed_trajectory, initial_state
        )
        total = result["total_loss"]

        # 数值梯度
        eps = 1e-6
        grad = np.zeros_like(predicted_params, dtype=np.float64)

        for i in range(len(predicted_params)):
            params_plus = predicted_params.copy()
            params_plus[i] += eps

            try:
                r_plus = self.compute_loss(
                    params_plus, observed_trajectory, initial_state
                )
                grad[i] = (r_plus["total_loss"] - total) / eps
            except Exception as e:
                logger.error("train_step 执行失败: %s", e)
                grad[i] = 0.0

        params_new = predicted_params - lr * grad
        result["gradient"] = grad
        result["updated_params"] = params_new

        return result

    def compute_parameter_uncertainty(self,
                                        model_predictions: List[np.ndarray],
                                        observed_trajectory: np.ndarray,
                                        initial_state: np.ndarray
                                        ) -> Dict[str, Any]:
        """计算物理参数不确定性的多假设检验

        对标 EMMA 的多随机种子统计验证:
          多次预测参数 → 仿真对比 → 标准差作为不确定性
        """
        n = len(model_predictions)
        losses = []
        params_stack = []

        for params in model_predictions:
            result = self.compute_loss(params, observed_trajectory, initial_state)
            losses.append(result["total_loss"])
            params_stack.append(params)

        params_arr = np.array(params_stack)
        mean_params = np.mean(params_arr, axis=0)
        std_params = np.std(params_arr, axis=0)

        return {
            "mean_params": mean_params,
            "std_params": std_params,
            "coefficient_of_variation": [
                float(s / max(abs(m), 1e-10))
                for m, s in zip(mean_params, std_params)
            ],
            "mean_loss": float(np.mean(losses)),
            "loss_std": float(np.std(losses)),
            "n_predictions": n,
        }

    def _compute_param_constraint_loss(self,
                                         params: np.ndarray) -> float:
        """对标 EMMA ReLU 参数约束惩罚"""
        loss = 0.0

        if not self._param_bounds:
            return 0.0

        for i, (lo, hi) in enumerate(self._param_bounds):
            if i >= len(params):
                break
            p = params[i]
            if lo is not None:
                loss += max(0.0, lo - p) ** 2
            if hi is not None:
                loss += max(0.0, p - hi) ** 2

        return loss

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "step_count": self._step_count,
            "avg_loss": round(float(np.mean(self._loss_history)), 6) if self._loss_history else 0,
            "dt": self._dt,
            "max_sim_steps": self._max_sim_steps,
            "n_param_bounds": len(self._param_bounds),
        }


# ═══════════════════════════════════════════════
#  内置物理方程模板 (对标 EMMA 的五种测试系统)
# ═══════════════════════════════════════════════

class PhysicsTemplates(BaseModule):
    """对标 EMMA 测试的五种标准物理系统的导数函数"""

    @staticmethod
    def pendulum(y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """单摆: θ'' = -(g/L)sinθ - c·θ'
        y = [θ, θ'], params = [L, c, g_offset]
        """
        theta, theta_dot = y[0], y[1]
        L, c = abs(params[0]) + 0.01, abs(params[1]) + 0.001
        g = 9.81 + params[2] if len(params) > 2 else 9.81
        return np.array([theta_dot, -(g / L) * np.sin(theta) - c * theta_dot])

    @staticmethod
    def mass_spring_damper(y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """质量弹簧阻尼: mx'' + cx' + kx = F
        y = [x, x'], params = [m, c, k]
        """
        x, v = y[0], y[1]
        m, c, k = abs(params[0]) + 0.01, abs(params[1]) + 0.001, abs(params[2]) + 0.01
        return np.array([v, -(c / m) * v - (k / m) * x])

    @staticmethod
    def slider_incline(y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """斜面滑块: x'' = g(sinα - μ·cosα)
        y = [x, x'], params = [α_deg, μ]
        """
        x, v = y[0], y[1]
        alpha = np.deg2rad(params[0])
        mu = abs(params[1]) + 0.001
        a = 9.81 * (np.sin(alpha) - mu * np.cos(alpha))
        return np.array([v, a])

    @staticmethod
    def exponential_decay(y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """指数衰减: dy/dt = -λ·y"""
        lam = abs(params[0]) + 0.001
        return np.array([-lam * y[0]])

    @staticmethod
    def lotka_volterra(y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Lotka-Volterra 捕食者-猎物:
        dx/dt = αx - βxy,  dy/dt = δxy - γy
        """
        x, y_val = y[0], y[1]
        a, b, d, g = [abs(p) + 0.001 for p in params[:4]]
        return np.array([a * x - b * x * y_val, d * x * y_val - g * y_val])

    @staticmethod
    def lorenz(y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Lorenz 混沌振荡器:
        dx/dt = σ(y-x), dy/dt = x(ρ-z)-y, dz/dt = xy-βz
        """
        x, yv, z = y[0], y[1], y[2]
        sigma, rho, beta = [abs(p) + 0.1 for p in params[:3]]
        return np.array([
            sigma * (yv - x),
            x * (rho - z) - yv,
            x * yv - beta * z,
        ])

    @staticmethod
    def double_pendulum(y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """混沌双摆 (平面双摆, 拉格朗日力学, 带可选线性阻尼)

        状态 y = [θ1, ω1, θ2, ω2], 角度从竖直向下测量 (rad), 角速度 (rad/s)
        params = [m1, m2, L1, L2, g, c1, c2]
          m1, m2 : 两摆质量 (kg)
          L1, L2 : 两摆长度 (m)
          g      : 重力加速度 (m/s^2), 缺省 9.81
          c1, c2 : 线性阻尼系数 (可选, 缺省 0; >0 令能量衰减利于训练稳定)

        经典无摩擦双摆运动方程 (myPhysicsLab 形式):
          Δ = θ2 - θ1
          den = 2m1 + m2 - m2·cos(2Δ)
          θ1'' = [-g(2m1+m2)sinθ1 - m2·g·sin(θ1-2θ2)
                  - 2sinΔ·m2·(ω2²L2 + ω1²L1·cosΔ)] / (L1·den)
          θ2'' = [2sinΔ·(ω1²L1(m1+m2) + g(m1+m2)cosθ1 + ω2²L2·m2·cosΔ)]
                 / (L2·den)
        注意: 无阻尼(C1=C2=0)时能量守恒, 相空间有界但轨迹混沌;
              加阻尼可避免数值发散, 贴近真实物理耗散系统。
        """
        theta1, omega1, theta2, omega2 = y[0], y[1], y[2], y[3]
        m1 = abs(params[0]) + 0.01
        m2 = abs(params[1]) + 0.01
        L1 = abs(params[2]) + 0.01
        L2 = abs(params[3]) + 0.01
        g = params[4] if len(params) > 4 else 9.81
        c1 = params[5] if len(params) > 5 else 0.0
        c2 = params[6] if len(params) > 6 else 0.0

        delta = theta2 - theta1
        den = 2.0 * m1 + m2 - m2 * np.cos(2.0 * delta)
        den = den if abs(den) > 1e-8 else 1e-8

        alpha1 = (-g * (2.0 * m1 + m2) * np.sin(theta1)
                  - m2 * g * np.sin(theta1 - 2.0 * theta2)
                  - 2.0 * np.sin(delta) * m2
                  * (omega2 ** 2 * L2 + omega1 ** 2 * L1 * np.cos(delta))
                  ) / (L1 * den) - c1 * omega1

        alpha2 = (2.0 * np.sin(delta)
                  * (omega1 ** 2 * L1 * (m1 + m2)
                     + g * (m1 + m2) * np.cos(theta1)
                     + omega2 ** 2 * L2 * m2 * np.cos(delta))
                  ) / (L2 * den) - c2 * omega2

        return np.array([omega1, alpha1, omega2, alpha2])


__all__ = ["PhysicsConstrainedLearner", "RK4Integrator", "PhysicsTemplates"]
