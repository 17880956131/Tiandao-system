# -*- coding: utf-8 -*-
"""
世界模型校准桥 — EMMA物理参数 → 世界模型参数校准
=====================================================

对标 EMMA 对 Tiandao 世界模型的增强:

  EMMA 论文:
    "用这些参数可以直接驱动仿真器，得到与真实系统高度吻合的轨迹。
     这与只能输出黑盒预测的纯数据驱动方法有本质区别。"

  Tiandao 应用:
    世界模型 (IWorldModel.predict) 是抽象状态空间中的预测。
    将 EMMA 推断的物理参数与感知层观测对齐后，
    可以校准世界模型的内部参数 (转移矩阵 / 融合权重)，
    使数字孪生更接近真实物理世界。

  校准流程:
    1. EMMA → 推断物理参数 (θ_explicit, z_implicit, c_calib)
    2. 世界模型 predict(state) → simulated trajectory
    3. EMMA 参数 → PhysicsLearner → 物理方程轨迹
    4. 对齐两个轨迹 → 计算校准 delta → 更新世界模型权重

  对标EMMA集成:
    "精确的物理参数将被用来校准和优化你的世界模型，
     使其模拟与预测更加可靠。"
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.world.physics.constrained.learner import RK4Integrator

logger = logging.getLogger(__name__)


class WorldModelCalibrationBridge(BaseModule):
    """世界模型校准桥 — EMMA 物理参数校准世界模型

    连接三大模块:
      1. JointPhysicalInference →  推断的物理参数
      2. WorldModel.predict()    →  抽象状态预测
      3. PhysicsConstrainedLearner → 物理方程轨迹

    校准目标:
      min ||world_model_trajectory - physics_equation_trajectory||
      通过调节世界模型的 fusion_weights / transition_matrix
    """

    def __init__(self):
        self._calibration_count = 0
        self._calibration_history: List[Dict] = []

    def calibrate(self,
                   world_model_predictions: np.ndarray,
                   physics_params: np.ndarray,
                   initial_state: np.ndarray,
                   physics_fn=None,
                   ) -> Dict[str, Any]:
        """校准世界模型预测与物理方程预测的偏差

        Args:
            world_model_predictions: 世界模型预测的状态轨迹 (T, state_dim)
            physics_params: 推断的物理参数 (param_dim,)
            initial_state: 初始状态 (state_dim,)
            physics_fn: 物理方程的导数函数

        Returns:
            {residual, calibration_matrix, consistency_score, ...}
        """
        self._calibration_count += 1

        # 1. 用推断的物理参数仿真物理方程轨迹
        if physics_fn is not None:
            integ = RK4Integrator()
            physics_traj = integ.integrate_trajectory(
                physics_fn, initial_state, physics_params,
                n_steps=len(world_model_predictions) - 1,
            )
        else:
            physics_traj = world_model_predictions

        # 2. 计算残差
        min_len = min(len(world_model_predictions), len(physics_traj))
        wm_traj = world_model_predictions[:min_len]
        ph_traj = physics_traj[:min_len]

        residual = wm_traj - ph_traj
        rmse = float(np.sqrt(np.mean(residual ** 2)))

        # 3. 对齐矩阵 (线性校正)
        calibration_matrix = self._compute_alignment_matrix(
            wm_traj, ph_traj
        )

        # 4. 校准一致性评分
        consistency = self._compute_calibration_consistency(
            wm_traj, ph_traj, calibration_matrix
        )

        # 5. 漂移检测
        drift = self._detect_trajectory_drift(wm_traj, ph_traj)

        result = {
            "rmse": round(rmse, 6),
            "calibration_matrix": calibration_matrix,
            "consistency_score": round(consistency, 4),
            "drift_per_step": round(drift, 6),
            "is_drifting": drift > 0.01,
            "min_length": min_len,
        }

        self._calibration_history.append(result)
        if len(self._calibration_history) > 100:
            self._calibration_history = self._calibration_history[-100:]

        return result

    def apply_to_world_model(self,
                               world_model,
                               calibration_result: Dict,
                               lr: float = 0.01):
        """将校准结果应用到世界模型

        对标 EMMA 论文:
          "这些精确的物理参数将被用来校准和优化你的世界模型"

        调节世界模型的 fusion_weights / transition_matrix。

        [P444] numpy 权重直写，未注册 Parameter：下方以 np.array 算术直接覆盖
        world_model._fusion_weights（写回 Python list，:143）与 _transition_matrix
        （写回 np.ndarray，:151），不经 nn.Parameter / requires_grad，断开 autograd。
        属一次性离线校正，非梯度训练路径。
        """
        cal_matrix = calibration_result.get("calibration_matrix")
        if cal_matrix is None:
            return

        try:
            if hasattr(world_model, "_fusion_weights"):
                wm_weights = world_model._fusion_weights
                calibrated = np.array(wm_weights) + lr * np.diag(cal_matrix)[:len(wm_weights)]
                world_model._fusion_weights = [max(0.01, min(0.99, w)) for w in calibrated]
                norm = sum(world_model._fusion_weights)
                if norm > 0:
                    world_model._fusion_weights = [w / norm for w in world_model._fusion_weights]

            elif hasattr(world_model, "_transition_matrix"):
                old_T = np.array(world_model._transition_matrix)
                new_T = old_T + lr * cal_matrix
                world_model._transition_matrix = new_T

            logger.info("[CalibrateBridge] WM calibrated with lr=%.4f", lr)
        except Exception as e:
            logger.debug("[CalibrateBridge] apply failed: %s", e)

    def verify_digital_twin_consistency(self,
                                          wm_prediction: np.ndarray,
                                          emma_params: np.ndarray,
                                          physics_fn,
                                          initial_state: np.ndarray,
                                          threshold: float = 0.05
                                          ) -> Dict[str, Any]:
        """验证数字孪生一致性 — 对标 EMMA 的最终验证

        EMMA 论文:
          "一个精确的数字孪生意味着:
           工程师可以在虚拟环境中对自动驾驶车辆进行安全测试"

        检验:
          用 EMMA 推断的参数 → 物理仿真
          vs
          世界模型预测
          → 如果残差 < threshold → 数字孪生可信
        """
        cal = self.calibrate(
            wm_prediction, emma_params, initial_state, physics_fn
        )

        return {
            "is_consistent": cal["rmse"] < threshold,
            "rmse": cal["rmse"],
            "threshold": threshold,
            "consistency_score": cal["consistency_score"],
            "drift": cal["drift_per_step"],
            "recommendation": (
                "digital_twin_trustable"
                if cal["rmse"] < threshold
                else "needs_recalibration" if cal["rmse"] < threshold * 2
                else "digital_twin_unreliable"
            ),
        }

    def _compute_alignment_matrix(self,
                                    wm_traj: np.ndarray,
                                    ph_traj: np.ndarray) -> np.ndarray:
        """计算对齐矩阵 A: min ||A·wm_traj_i - ph_traj_i||"""
        try:
            A, residuals, rank, s = np.linalg.lstsq(
                wm_traj, ph_traj, rcond=None
            )
            return A
        except np.linalg.LinAlgError as e:
            logger.warning("_compute_alignment_matrix 执行失败: %s", e)
            return np.eye(wm_traj.shape[1])

    def _compute_calibration_consistency(self,
                                           wm: np.ndarray,
                                           ph: np.ndarray,
                                           A: np.ndarray) -> float:
        """计算校准一致性评分"""
        corrected = wm @ A
        errors = np.linalg.norm(corrected - ph, axis=1)
        mean_error = np.mean(errors)
        consistency = 1.0 / (1.0 + mean_error)
        return float(consistency)

    def _detect_trajectory_drift(self,
                                  wm: np.ndarray,
                                  ph: np.ndarray) -> float:
        """检测预测轨迹的漂移倾向"""
        if len(wm) < 10:
            return 0.0

        errors = np.linalg.norm(wm - ph, axis=1)
        window = max(1, len(errors) // 4)

        early = np.mean(errors[:window])
        late = np.mean(errors[-window:])

        drift_rate = (late - early) / max(len(errors), 1)
        return float(max(0, drift_rate))

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "calibration_count": self._calibration_count,
            "avg_consistency": round(
                float(np.mean([h.get("consistency_score", 0)
                               for h in self._calibration_history])), 4
            ),
        }


__all__ = ["WorldModelCalibrationBridge"]
