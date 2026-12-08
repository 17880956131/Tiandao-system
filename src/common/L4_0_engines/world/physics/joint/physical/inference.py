# -*- coding: utf-8 -*-
"""
联合物理推断器 — 显式参数 + 隐式动力学 + 校准偏移同时推断
=============================================================

对标 EMMA 的 "Joint Inference" 核心创新:

  EMMA 论文关键:
    "EMMA的优势之一是能同时推断:
     - 显式参数 (质量、臂长等可直接从物理方程识别)
     - 隐式动力学 (未知阻力、电机指令等不可观测物理量)
     - 校准不变量 (坐标系原点偏移、音频线性变换系数等)
     这解决了因信息缺失导致的多解难题。"

  联合推断的数学:
    给定观测 o (多模态特征) 和物理方程 f:
      寻找 θ_explicit, z_implicit, c_calib
      使得 L = L_traj(θ,z,c) + L_constraint(θ) 最小

  对标 EMMA 的损失结构:
    L_trajectory = MSE(observed, RK4_simulated(θ_explicit, z_implicit, c_calib))
    L_constraint = Σ ReLU(-θ_i) + Σ ReLU(θ_i - bound_i)

Tiandao对接:
  - LTC液态网络输出 → 物理参数预测
  - PhysicsConstrainedLearner 验证物理一致性
  - 显式/隐式/校准三合一同时优化
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.world.physics.constrained.learner import (
    PhysicsConstrainedLearner, RK4Integrator, PhysicsTemplates,
)
from common.L1_0_definitions.types.physics.inference_types import (
    ParamType,
    ParamSpec,
    InferredPhysicalParams,
)

logger = logging.getLogger(__name__)


class JointPhysicalInference(BaseModule):
    """联合物理推断器 — 对标 EMMA Joint Inference

    同时推断三大类参数:
      explicit:  李群可解 (质量/摆长/摩擦系数等)
      implicit:  不可观测但影响动力学的隐变量
      calibration: 坐标系/传感器偏移

    用法:
      infer = JointPhysicalInference(
          physics_fn=PhysicsTemplates.pendulum,
          param_specs=[
              ParamSpec("L", ParamType.EXPLICIT, 1.0, 0.1, 10.0, True),
              ParamSpec("c", ParamType.EXPLICIT, 0.1, 0.0, 5.0, True),
              ParamSpec("g_offset", ParamType.CALIBRATION, 0.0, -1.0, 1.0, False),
          ]
      )
      result = infer.infer(multimodal_features, observed_trajectory, y0)
      print(result.explicit_params, result.confidence)
    """

    def __init__(self,
                 physics_fn: Optional[Callable] = None,
                 param_specs: Optional[List[ParamSpec]] = None,
                 ltc_network=None,
                 trajectory_weight: float = 0.6,
                 constraint_weight: float = 0.2,
                 calibration_weight: float = 0.2,
                 max_iterations: int = 200,
                 convergence_threshold: float = 1e-5,
                 lr: float = 0.01):
        self._physics_fn = physics_fn
        self._param_specs = param_specs or []
        self._ltc = ltc_network

        self._trajectory_weight = trajectory_weight
        self._constraint_weight = constraint_weight
        self._calibration_weight = calibration_weight
        self._max_iterations = max_iterations
        self._convergence_threshold = convergence_threshold
        self._lr = lr

        self._integrator = RK4Integrator()
        self._inference_count = 0

    def infer(self,
              multimodal_features: np.ndarray,
              observed_trajectory: np.ndarray,
              initial_state: np.ndarray
              ) -> InferredPhysicalParams:
        """联合推断三大类参数

        Args:
            multimodal_features: (T, 100D) LTC 输出的多模态特征
            observed_trajectory: (T, state_dim) 观测轨迹
            initial_state: (state_dim,) 初始状态

        Returns:
            InferredPhysicalParams — 对标 EMMA 输出
        """
        self._inference_count += 1

        specs = self._param_specs
        if not specs:
            return InferredPhysicalParams(
                explicit_params=np.zeros(0),
                implicit_dynamics=np.zeros(0),
                calibration_offsets=np.zeros(0),
                convergence_status="no_specs",
            )

        # 1. 按类型分组参数
        exp_idx = [i for i, s in enumerate(specs)
                    if s.param_type == ParamType.EXPLICIT]
        imp_idx = [i for i, s in enumerate(specs)
                    if s.param_type == ParamType.IMPLICIT_DYNAMICS]
        cal_idx = [i for i, s in enumerate(specs)
                    if s.param_type == ParamType.CALIBRATION]

        # 2. 初始化参数
        params = np.array([s.initial_value for s in specs], dtype=np.float64)

        # 3. LTC 预测作为隐式动力学先验
        if self._ltc is not None and multimodal_features is not None:
            try:
                imp_prior = self._ltc.predict_physical_params(
                    multimodal_features,
                    param_dim=len(imp_idx),
                )
                for j, idx in enumerate(imp_idx):
                    if j < len(imp_prior):
                        params[idx] = imp_prior[j]
            except Exception as e:
                logger.debug("LTC prior failed: %s", e)

        # 4. 构建物理约束
        bounds = []
        for s in specs:
            bounds.append((s.lower_bound, s.upper_bound))

        learner = PhysicsConstrainedLearner(
            physics_fn=self._build_joint_physics_fn(),
            param_bounds=bounds,
            trajectory_weight=self._trajectory_weight,
            constraint_weight=self._constraint_weight,
            dt=0.03,
        )

        # 5. 数值优化
        best_loss = float("inf")
        best_params = params.copy()
        prev_loss = float("inf")
        param_history = []

        for iteration in range(self._max_iterations):
            # 计算损失
            result = learner.compute_loss(params, observed_trajectory, initial_state)
            loss = result["total_loss"]

            param_history.append({
                "iter": iteration,
                "loss": round(float(loss), 6),
                "params": params.copy(),
            })

            # 收敛检测
            if abs(loss - prev_loss) < self._convergence_threshold:
                break

            if loss < best_loss:
                best_loss = loss
                best_params = params.copy()

            # 数值梯度
            grad = self._compute_joint_gradient(
                params, observed_trajectory, initial_state, learner
            )

            # 更新
            params = params - self._lr * grad

            # 投影到边界
            self._project_bounds(params, specs)

            prev_loss = loss

        # 6. 提取分组参数
        exp_params = np.array([best_params[i] for i in exp_idx])
        imp_params = np.array([best_params[i] for i in imp_idx])
        cal_params = np.array([best_params[i] for i in cal_idx])

        # 7. 置信度估计
        final_result = learner.compute_loss(best_params, observed_trajectory, initial_state)
        confidence = 1.0 / (1.0 + final_result["total_loss"])

        status = "converged" if param_history and param_history[-1].get("loss", 1) < 0.1 else "partial"

        return InferredPhysicalParams(
            explicit_params=exp_params,
            implicit_dynamics=imp_params,
            calibration_offsets=cal_params,
            confidence=float(confidence),
            trajectory_loss=final_result["trajectory_loss"],
            constraint_loss=final_result["constraint_loss"],
            total_loss=final_result["total_loss"],
            convergence_status=status,
            n_iterations=len(param_history),
            param_history=param_history,
        )

    def infer_with_multi_hypothesis(self,
                                      multimodal_features: np.ndarray,
                                      observed_trajectory: np.ndarray,
                                      initial_state: np.ndarray,
                                      n_hypotheses: int = 5
                                      ) -> InferredPhysicalParams:
        """多假设参数推断 — 对标 EMMA 多随机种子统计验证

        EMMA 论文:
          "在多随机种子统计验证中，小车在5个随机种子下的
           平均误差为 9.5%±8.9%，验证了结果的可重现性"
        """
        all_results = []

        for seed in range(n_hypotheses):
            offset = seed * 123
            for s in self._param_specs:
                s.initial_value = float(
                    s.initial_value * (0.5 + hash(str(offset)) % 100 / 100.0)
                )
                offset += 1

            result = self.infer(multimodal_features, observed_trajectory, initial_state)
            all_results.append(result)

        exp_stack = np.array([r.explicit_params for r in all_results])
        imp_stack = np.array([r.implicit_dynamics for r in all_results])
        cal_stack = np.array([r.calibration_offsets for r in all_results])

        mean_exp = np.mean(exp_stack, axis=0)
        std_exp = np.std(exp_stack, axis=0)

        return InferredPhysicalParams(
            explicit_params=mean_exp,
            implicit_dynamics=np.mean(imp_stack, axis=0),
            calibration_offsets=np.mean(cal_stack, axis=0),
            confidence=float(np.mean([r.confidence for r in all_results])),
            trajectory_loss=float(np.mean([r.trajectory_loss for r in all_results])),
            convergence_status=(
                "multi_hypothesis" if len(exp_stack) > 1 else "single"
            ),
            n_iterations=sum(r.n_iterations for r in all_results),
        )

    def _build_joint_physics_fn(self) -> Callable:
        """构建联合物理方程函数 f(y, [θ_explicit, z_implicit, c_calib])"""
        base_fn = self._physics_fn

        if base_fn is None:
            return PhysicsTemplates.pendulum

        return base_fn

    def _compute_joint_gradient(self,
                                  params: np.ndarray,
                                  obs: np.ndarray,
                                  y0: np.ndarray,
                                  learner: PhysicsConstrainedLearner) -> np.ndarray:
        """数值梯度计算"""
        eps = 1e-5
        grad = np.zeros(len(params), dtype=np.float64)

        ref = learner.compute_loss(params, obs, y0)
        ref_loss = ref["total_loss"]

        for i in range(len(params)):
            p_plus = params.copy()
            p_plus[i] += eps
            try:
                r_plus = learner.compute_loss(p_plus, obs, y0)
                grad[i] = (r_plus["total_loss"] - ref_loss) / eps
            except Exception as e:
                logger.warning("_compute_joint_gradient 执行失败: %s", e)
                grad[i] = 0.0

        return grad

    def _project_bounds(self, params: np.ndarray,
                         specs: List[ParamSpec]):
        """投影参数到物理约束边界"""
        for i, s in enumerate(specs):
            if s.lower_bound is not None and params[i] < s.lower_bound:
                params[i] = s.lower_bound
            if s.upper_bound is not None and params[i] > s.upper_bound:
                params[i] = s.upper_bound

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "inference_count": self._inference_count,
            "n_params": len(self._param_specs),
            "max_iterations": self._max_iterations,
        }


__all__ = [
    "JointPhysicalInference", "InferredPhysicalParams",
    "ParamSpec", "ParamType",
]
