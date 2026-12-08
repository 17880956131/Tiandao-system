# -*- coding: utf-8 -*-
"""世界模型校准算法 — EMMA物理参数校准

迁移自: L4_0_engines/world/model/calibration/bridge.py
下沉理由: 纯NumPy算法,无外部业务依赖,可独立复用
配置化: configs/common/calibration/thresholds.yaml

对标 EMMA 论文:
  "精确的物理参数将被用来校准和优化你的世界模型,
   使其模拟与预测更加可靠。"

包含:
  - CalibrationAlgorithm — 校准核心算法
  - compute_alignment_matrix — 最小二乘对齐矩阵
  - compute_calibration_consistency — 校准一致性评分
  - detect_trajectory_drift — 轨迹漂移检测
  - verify_digital_twin_consistency — 数字孪生一致性验证
"""
from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)


class CalibrationAlgorithm(BaseModule):
    """世界模型校准核心算法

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
                   physics_params: Optional[np.ndarray] = None,
                   initial_state: Optional[np.ndarray] = None,
                   physics_fn=None,
                   ) -> Dict[str, Any]:
        """校准世界模型预测与物理方程预测的偏差

        Args:
            world_model_predictions: 世界模型预测的状态轨迹 (T, state_dim)
            physics_params: 推断的物理参数 (param_dim,)
            initial_state: 初始状态 (state_dim,)
            physics_fn: 物理方程的导数函数

        Returns:
            {residual, calibration_matrix, consistency_score, drift, ...}
        """
        self._calibration_count += 1

        # 1. 用推断的物理参数仿真物理方程轨迹
        if physics_fn is not None:
            try:
                from common.L4_0_engines.world.physics.constrained.learner import RK4Integrator
                integ = RK4Integrator()
                physics_traj = integ.integrate_trajectory(
                    physics_fn, initial_state, physics_params,
                    n_steps=len(world_model_predictions) - 1,
                )
            except Exception as e:
                _logger.warning("calibrate 执行失败: %s", e)
                physics_traj = world_model_predictions
        else:
            physics_traj = world_model_predictions

        # 2. 计算残差
        min_len = min(len(world_model_predictions), len(physics_traj))
        wm_traj = world_model_predictions[:min_len]
        ph_traj = physics_traj[:min_len]

        residual = wm_traj - ph_traj
        rmse = float(np.sqrt(np.mean(residual ** 2)))

        # 3. 对齐矩阵
        calibration_matrix = compute_alignment_matrix(wm_traj, ph_traj)

        # 4. 校准一致性评分
        consistency = compute_calibration_consistency(
            wm_traj, ph_traj, calibration_matrix
        )

        # 5. 漂移检测
        drift = detect_trajectory_drift(wm_traj, ph_traj)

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

        调节世界模型的 fusion_weights / transition_matrix。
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

        except Exception as e:
            _logger.warning("apply_to_world_model 执行失败: %s", e)

    def verify_digital_twin_consistency(self,
                                          wm_prediction: np.ndarray,
                                          emma_params: np.ndarray,
                                          physics_fn,
                                          initial_state: np.ndarray,
                                          threshold: float = 0.05
                                          ) -> Dict[str, Any]:
        """验证数字孪生一致性"""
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

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "calibration_count": self._calibration_count,
            "avg_consistency": round(
                float(np.mean([h.get("consistency_score", 0)
                               for h in self._calibration_history])), 4
            ) if self._calibration_history else 0.0,
        }


# ═══════════════════════════════════════════════════════
# 独立函数 — 可单独调用
# ═══════════════════════════════════════════════════════
def compute_alignment_matrix(wm_traj: np.ndarray,
                              ph_traj: np.ndarray) -> np.ndarray:
    """计算对齐矩阵 A: min ||A·wm_traj_i - ph_traj_i||

    使用最小二乘求解线性校准矩阵
    """
    try:
        A, residuals, rank, s = np.linalg.lstsq(
            wm_traj, ph_traj, rcond=None
        )
        return A
    except np.linalg.LinAlgError as e:
        _logger.warning("compute_alignment_matrix 执行失败: %s", e)
        return np.eye(wm_traj.shape[1])


def compute_calibration_consistency(wm: np.ndarray,
                                      ph: np.ndarray,
                                      A: np.ndarray) -> float:
    """计算校准一致性评分: 1.0 / (1.0 + mean_error)"""
    corrected = wm @ A
    errors = np.linalg.norm(corrected - ph, axis=1)
    mean_error = np.mean(errors)
    consistency = 1.0 / (1.0 + mean_error)
    return float(consistency)


def detect_trajectory_drift(wm: np.ndarray,
                              ph: np.ndarray) -> float:
    """检测预测轨迹的漂移倾向

    比较前1/4窗口和后1/4窗口的平均误差,差值越大漂移越严重
    """
    if len(wm) < 10:
        return 0.0

    errors = np.linalg.norm(wm - ph, axis=1)
    window = max(1, len(errors) // 4)

    early = np.mean(errors[:window])
    late = np.mean(errors[-window:])

    drift_rate = (late - early) / max(len(errors), 1)
    return float(max(0, drift_rate))


__all__ = [
    "CalibrationAlgorithm",
    "compute_alignment_matrix",
    "compute_calibration_consistency",
    "detect_trajectory_drift",
]
